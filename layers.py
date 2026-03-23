"""
layers.py
---------
Custom Keras layers used by the Molecular VAE.

  - RelationalGraphConvLayer  : message-passing over typed bonds
  - Sampling                  : VAE re-parameterisation trick
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class RelationalGraphConvLayer(keras.layers.Layer):
    """Single relational graph convolution over a typed-bond graph.

    Takes (adjacency, features) as input where:
      adjacency : (batch, BOND_DIM, N, N)  – bond-type adjacency matrices
      features  : (batch, N, atom_dim)      – per-atom feature vectors

    Outputs an updated feature tensor of shape (batch, N, units).
    """

    def __init__(
        self,
        units: int = 128,
        activation: str = "relu",
        use_bias: bool = False,
        kernel_initializer: str = "glorot_uniform",
        bias_initializer: str = "zeros",
        kernel_regularizer=None,
        bias_regularizer=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.units              = units
        self.activation         = keras.activations.get(activation)
        self.use_bias           = use_bias
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.bias_initializer   = keras.initializers.get(bias_initializer)
        self.kernel_regularizer = keras.regularizers.get(kernel_regularizer)
        self.bias_regularizer   = keras.regularizers.get(bias_regularizer)

    # ------------------------------------------------------------------
    def build(self, input_shape):
        bond_dim = input_shape[0][1]   # BOND_DIM
        atom_dim = input_shape[1][2]   # current feature width

        self.kernel = self.add_weight(
            shape=(bond_dim, atom_dim, self.units),
            initializer=self.kernel_initializer,
            regularizer=self.kernel_regularizer,
            trainable=True,
            name="W",
            dtype=tf.float32,
        )
        if self.use_bias:
            self.bias = self.add_weight(
                shape=(bond_dim, 1, self.units),
                initializer=self.bias_initializer,
                regularizer=self.bias_regularizer,
                trainable=True,
                name="b",
                dtype=tf.float32,
            )
        self.built = True

    # ------------------------------------------------------------------
    def call(self, inputs, training: bool = False):
        adjacency, features = inputs

        # Aggregate neighbour messages for each bond type
        # adjacency : (batch, bond_dim, N, N)
        # features  : (batch, N, atom_dim)  ->  (batch, 1, N, atom_dim)
        x = tf.matmul(adjacency, features[:, None, :, :])   # (batch, bond_dim, N, atom_dim)

        # Linear transform per bond type
        x = tf.matmul(x, self.kernel)                       # (batch, bond_dim, N, units)

        if self.use_bias:
            x += self.bias

        # Sum contributions from all bond types
        x_reduced = tf.reduce_sum(x, axis=1)                # (batch, N, units)

        return self.activation(x_reduced)

    # ------------------------------------------------------------------
    def get_config(self):
        base = super().get_config()
        base.update(
            units=self.units,
            activation=keras.activations.serialize(self.activation),
            use_bias=self.use_bias,
        )
        return base


class Sampling(layers.Layer):
    """VAE re-parameterisation trick: z = μ + ε·exp(½·log_var).

    Inputs : [z_mean, z_log_var]   each (batch, latent_dim)
    Output : z sample               (batch, latent_dim)
    """

    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_log_var)[0]
        dim   = tf.shape(z_log_var)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon