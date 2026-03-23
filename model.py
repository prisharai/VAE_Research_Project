"""
model.py
--------
Encoder, decoder, and the full MoleculeGenerator VAE (Keras Model subclass).
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import (
    BOND_DIM, ATOM_DIM, LATENT_DIM,
    ENCODER_GCONV_UNITS, ENCODER_DENSE_UNITS,
    DECODER_DENSE_UNITS, DROPOUT_RATE,
    NUM_ATOMS,
)
from layers import RelationalGraphConvLayer, Sampling
from data_utils import graph_to_molecule


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

def get_encoder(
    gconv_units: list[int]  = ENCODER_GCONV_UNITS,
    dense_units: list[int]  = ENCODER_DENSE_UNITS,
    dropout_rate: float     = DROPOUT_RATE,
    latent_dim: int         = LATENT_DIM,
    adjacency_shape: tuple  = (BOND_DIM, NUM_ATOMS, NUM_ATOMS),
    feature_shape: tuple    = (NUM_ATOMS, ATOM_DIM),
) -> keras.Model:
    """Build and return the graph encoder.

    Architecture
    ------------
    Graph inputs
      → one or more RelationalGraphConvLayer (typed-bond message passing)
      → GlobalAveragePooling1D  (graph-level embedding)
      → Dense + Dropout blocks
      → z_mean, log_var  (both of size latent_dim)
    """
    adjacency = keras.layers.Input(shape=adjacency_shape, name="enc_adjacency")
    features  = keras.layers.Input(shape=feature_shape,   name="enc_features")

    x = features
    for i, units in enumerate(gconv_units):
        x = RelationalGraphConvLayer(units, name=f"rgcl_{i}")([adjacency, x])

    x = keras.layers.GlobalAveragePooling1D(name="graph_pool")(x)

    for i, units in enumerate(dense_units):
        x = layers.Dense(units, activation="relu", name=f"enc_dense_{i}")(x)
        x = layers.Dropout(dropout_rate, name=f"enc_drop_{i}")(x)

    z_mean  = layers.Dense(latent_dim, dtype="float32", name="z_mean")(x)
    log_var = layers.Dense(latent_dim, dtype="float32", name="log_var")(x)

    return keras.Model([adjacency, features], [z_mean, log_var], name="encoder")


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

def get_decoder(
    dense_units: list[int]  = DECODER_DENSE_UNITS,
    dropout_rate: float     = DROPOUT_RATE,
    latent_dim: int         = LATENT_DIM,
    adjacency_shape: tuple  = (BOND_DIM, NUM_ATOMS, NUM_ATOMS),
    feature_shape: tuple    = (NUM_ATOMS, ATOM_DIM),
) -> keras.Model:
    """Build and return the graph decoder.

    Architecture
    ------------
    z  (latent_dim,)
      → Dense(tanh) + Dropout blocks
      → Dense → Reshape → symmetrise → Softmax  →  adjacency
      → Dense → Reshape → Softmax                →  features
    """
    latent_inputs = keras.Input(shape=(latent_dim,), name="z")

    x = latent_inputs
    for i, units in enumerate(dense_units):
        x = layers.Dense(units, activation="tanh", name=f"dec_dense_{i}")(x)
        x = layers.Dropout(dropout_rate, name=f"dec_drop_{i}")(x)

    # ---- Adjacency branch ----
    x_adj = layers.Dense(
        tf.math.reduce_prod(adjacency_shape), name="dec_adj_flat"
    )(x)
    x_adj = layers.Reshape(adjacency_shape, name="dec_adj_reshape")(x_adj)
    # Force symmetry in the atom-atom dimensions
    x_adj = (x_adj + tf.transpose(x_adj, (0, 1, 3, 2))) / 2
    x_adj = layers.Softmax(axis=1, name="dec_adj_softmax")(x_adj)

    # ---- Feature branch ----
    x_feat = layers.Dense(
        tf.math.reduce_prod(feature_shape), name="dec_feat_flat"
    )(x)
    x_feat = layers.Reshape(feature_shape, name="dec_feat_reshape")(x_feat)
    x_feat = layers.Softmax(axis=2, name="dec_feat_softmax")(x_feat)

    return keras.Model(
        latent_inputs,
        outputs=[x_adj, x_feat],
        name="decoder",
    )


# ---------------------------------------------------------------------------
# Full VAE
# ---------------------------------------------------------------------------

class MoleculeGenerator(keras.Model):
    """Variational Autoencoder for molecular graphs.

    Training objective
    ------------------
    L = KL divergence
      + property prediction loss  (QED)
      + adjacency reconstruction  (cross-entropy)
      + feature  reconstruction   (cross-entropy)
      + gradient penalty          (Lipschitz regularisation)
    """

    def __init__(
        self,
        encoder: keras.Model,
        decoder: keras.Model,
        max_len: int,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.encoder  = encoder
        self.decoder  = decoder
        self.max_len  = max_len
        self.property_prediction_layer = layers.Dense(1, name="qed_pred")

        self.train_total_loss_tracker = keras.metrics.Mean(name="train_total_loss")
        self.val_total_loss_tracker   = keras.metrics.Mean(name="val_total_loss")

    # ------------------------------------------------------------------
    # Keras metrics property (required for .fit() to track them)
    # ------------------------------------------------------------------
    @property
    def metrics(self):
        return [self.train_total_loss_tracker, self.val_total_loss_tracker]

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    def call(self, inputs, training: bool = False):
        z_mean, log_var = self.encoder(inputs, training=training)
        z = Sampling()([z_mean, log_var])
        gen_adjacency, gen_features = self.decoder(z, training=training)
        property_pred = self.property_prediction_layer(z_mean)
        return z_mean, log_var, property_pred, gen_adjacency, gen_features

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------
    def train_step(self, data):
        adjacency_tensor, feature_tensor, qed_tensor = data[0]
        graph_real = [adjacency_tensor, feature_tensor]
        self.batch_size = tf.shape(qed_tensor)[0]

        with tf.GradientTape() as tape:
            z_mean, z_log_var, qed_pred, gen_adjacency, gen_features = self(
                graph_real, training=True
            )
            graph_generated = [gen_adjacency, gen_features]
            total_loss = self._compute_loss(
                z_log_var, z_mean, qed_tensor, qed_pred,
                graph_real, graph_generated,
            )

        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.train_total_loss_tracker.update_state(total_loss)
        return {"loss": self.train_total_loss_tracker.result()}

    # ------------------------------------------------------------------
    # Validation step
    # ------------------------------------------------------------------
    def test_step(self, data):
        adjacency_tensor, feature_tensor, qed_tensor = data[0]
        graph_real = [adjacency_tensor, feature_tensor]
        self.batch_size = tf.shape(qed_tensor)[0]

        z_mean, z_log_var, qed_pred, gen_adjacency, gen_features = self(
            graph_real, training=False
        )
        graph_generated = [gen_adjacency, gen_features]
        total_loss = self._compute_loss(
            z_log_var, z_mean, qed_tensor, qed_pred,
            graph_real, graph_generated,
        )
        self.val_total_loss_tracker.update_state(total_loss)
        return {"val_loss": self.val_total_loss_tracker.result()}

    # ------------------------------------------------------------------
    # Loss computation
    # ------------------------------------------------------------------
    def _compute_loss(
        self,
        z_log_var, z_mean,
        qed_true, qed_pred,
        graph_real, graph_generated,
    ) -> tf.Tensor:
        adjacency_real, features_real = graph_real
        adjacency_gen,  features_gen  = graph_generated

        adjacency_loss = tf.reduce_mean(
            tf.reduce_sum(
                keras.losses.categorical_crossentropy(adjacency_real, adjacency_gen),
                axis=(1, 2),
            )
        )
        features_loss = tf.reduce_mean(
            tf.reduce_sum(
                keras.losses.categorical_crossentropy(features_real, features_gen),
                axis=(1),
            )
        )
        kl_loss = -0.5 * tf.reduce_sum(
            1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1
        )
        kl_loss = tf.reduce_mean(kl_loss)

        property_loss = tf.reduce_mean(
            keras.losses.binary_crossentropy(qed_true, qed_pred)
        )

        graph_loss = self._gradient_penalty(graph_real, graph_generated)

        return kl_loss + property_loss + graph_loss + adjacency_loss + features_loss

    # ------------------------------------------------------------------
    # Gradient penalty (Lipschitz regularisation)
    # ------------------------------------------------------------------
    def _gradient_penalty(
        self,
        graph_real: list[tf.Tensor],
        graph_generated: list[tf.Tensor],
    ) -> tf.Tensor:
        adjacency_real,      features_real      = graph_real
        adjacency_generated, features_generated = graph_generated

        alpha = tf.random.uniform([self.batch_size])
        alpha_adj  = tf.reshape(alpha, (self.batch_size, 1, 1, 1))
        alpha_feat = tf.reshape(alpha, (self.batch_size, 1, 1))

        adjacency_interp = adjacency_real * alpha_adj  + (1 - alpha_adj)  * adjacency_generated
        features_interp  = features_real  * alpha_feat + (1 - alpha_feat) * features_generated

        with tf.GradientTape() as tape:
            tape.watch(adjacency_interp)
            tape.watch(features_interp)
            _, _, logits, _, _ = self(
                [adjacency_interp, features_interp], training=True
            )

        grads = tape.gradient(logits, [adjacency_interp, features_interp])
        grads_adj_penalty  = (1 - tf.norm(grads[0], axis=1)) ** 2
        grads_feat_penalty = (1 - tf.norm(grads[1], axis=2)) ** 2

        return tf.reduce_mean(
            tf.reduce_mean(grads_adj_penalty,  axis=(-2, -1))
            + tf.reduce_mean(grads_feat_penalty, axis=(-1))
        )

    # ------------------------------------------------------------------
    # Molecule generation (inference)
    # ------------------------------------------------------------------
    def inference(self, batch_size: int) -> list:
        """Sample `batch_size` molecules from the prior."""
        z = tf.random.normal((batch_size, LATENT_DIM))
        recon_adj, recon_feat = self.decoder.predict(z, verbose=0)

        # Discretise adjacency
        adjacency = tf.argmax(recon_adj, axis=1)
        adjacency = tf.one_hot(adjacency, depth=BOND_DIM, axis=1)
        adjacency = tf.linalg.set_diag(
            adjacency, tf.zeros(tf.shape(adjacency)[:-1])
        )

        # Discretise features
        features = tf.argmax(recon_feat, axis=2)
        features = tf.one_hot(features, depth=ATOM_DIM, axis=2)

        return [
            graph_to_molecule([adjacency[i].numpy(), features[i].numpy()])
            for i in range(batch_size)
        ]

    # ------------------------------------------------------------------
    # Latent-space interpolation
    # ------------------------------------------------------------------
    def interpolate(
        self,
        smiles_a: str,
        smiles_b: str,
        steps: int = 8,
    ) -> list:
        """Generate molecules by linearly interpolating between two SMILES
        strings in latent space.

        Returns a list of ``steps`` RDKit molecule objects (or None).
        """
        from data_utils import smiles_to_graph
        import numpy as np

        def _encode(smi: str) -> np.ndarray:
            adj, feat = smiles_to_graph(smi)
            adj  = adj[None]   # add batch dim
            feat = feat[None]
            z_mean, _ = self.encoder.predict([adj, feat], verbose=0)
            return z_mean[0]

        z_a = _encode(smiles_a)
        z_b = _encode(smiles_b)

        molecules = []
        for t in np.linspace(0, 1, steps):
            z = (1 - t) * z_a + t * z_b
            z_tensor = tf.constant(z[None], dtype=tf.float32)
            recon_adj, recon_feat = self.decoder.predict(z_tensor, verbose=0)

            adjacency = tf.argmax(recon_adj, axis=1)
            adjacency = tf.one_hot(adjacency, depth=BOND_DIM, axis=1)
            adjacency = tf.linalg.set_diag(
                adjacency, tf.zeros(tf.shape(adjacency)[:-1])
            )
            features = tf.argmax(recon_feat, axis=2)
            features = tf.one_hot(features, depth=ATOM_DIM, axis=2)

            mol = graph_to_molecule([adjacency[0].numpy(), features[0].numpy()])
            molecules.append(mol)

        return molecules


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def build_model(max_mol_size: int) -> MoleculeGenerator:
    """Instantiate encoder, decoder, and the full VAE."""
    encoder = get_encoder()
    decoder = get_decoder()
    model   = MoleculeGenerator(encoder, decoder, max_mol_size)
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=__import__("config").VAE_LR
    )
    model.compile(optimizer)
    return model