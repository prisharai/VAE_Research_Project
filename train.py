"""
train.py
--------
Main entry point: loads data, trains the Molecular VAE, evaluates generated
molecules, and produces all visualisation outputs.

Usage
-----
    python train.py                    # uses defaults from config.py
    python train.py --epochs 50 --n 8000
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import tensorflow as tf

# --- project imports --------------------------------------------------------
import config as cfg
from data_utils import load_dataset, evaluate_generated_molecules
from model import build_model
from visualize import (
    plot_latent_space,
    plot_training_curves,
    plot_generated_grid,
    plot_property_histogram,
    plot_interpolation,
)

os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
os.makedirs(cfg.RESULTS_DIR,    exist_ok=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train the Molecular VAE")
    p.add_argument("--data",   default=cfg.DATA_PATH,   help="Path to CSV")
    p.add_argument("--epochs", default=cfg.EPOCHS,      type=int)
    p.add_argument("--batch",  default=cfg.BATCH_SIZE,  type=int)
    p.add_argument("--n",      default=8000,            type=int,
                   help="Max training samples to load")
    p.add_argument("--gen",    default=100,             type=int,
                   help="Molecules to generate after training")
    p.add_argument("--no-plot", action="store_true",
                   help="Skip all plotting (useful for headless runs)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

def make_callbacks(checkpoint_dir: str) -> list:
    ckpt_path = os.path.join(checkpoint_dir, "epoch_{epoch:03d}.weights.h5")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=ckpt_path,
            save_weights_only=True,
            save_freq="epoch",
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="loss",
            factor=0.5,
            patience=5,
            min_lr=1e-9,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            os.path.join(cfg.RESULTS_DIR, "training_log.csv")
        ),
    ]
    return callbacks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # ---- Load data ---------------------------------------------------------
    print("\n" + "="*60)
    print("  Molecular VAE — Training Pipeline")
    print("="*60 + "\n")

    (
        train_adj, train_feat, train_qed,
        val_adj,   val_feat,   val_qed,
    ) = load_dataset(
        path=args.data,
        n_samples=args.n,
    )

    # ---- Build model -------------------------------------------------------
    max_mol_size = max(
        np.sum(train_feat[:, :, :-1].sum(axis=-1) > 0, axis=-1).max(),
        1,
    )
    model = build_model(max_mol_size=int(max_mol_size))

    model.encoder.summary()
    model.decoder.summary()

    # ---- Train -------------------------------------------------------------
    print(f"\nTraining for {args.epochs} epoch(s) …\n")
    history = model.fit(
        [train_adj, train_feat, train_qed],
        epochs=args.epochs,
        batch_size=args.batch,
        validation_data=([val_adj, val_feat, val_qed],),
        callbacks=make_callbacks(cfg.CHECKPOINT_DIR),
    )

    # ---- Save final weights ------------------------------------------------
    final_weights = os.path.join(cfg.CHECKPOINT_DIR, "final.weights.h5")
    model.save_weights(final_weights)
    print(f"\nFinal weights saved → {final_weights}")

    # ---- Generate molecules ------------------------------------------------
    print(f"\nGenerating {args.gen} molecules …")
    generated = model.inference(args.gen)
    metrics   = evaluate_generated_molecules(generated)

    print(
        f"\n  Validity   : {metrics['validity']:.1%}  ({metrics['n_valid']}/{metrics['n_total']})"
        f"\n  Uniqueness : {metrics['uniqueness']:.1%}  ({metrics['n_unique']}/{metrics['n_valid']})"
    )

    # ---- Plots -------------------------------------------------------------
    if not args.no_plot:
        print("\nGenerating plots …")

        # Training curves
        plot_training_curves(history)

        # Latent space (use a small subset to keep it readable)
        n_plot = min(500, len(train_qed))
        plot_latent_space(
            model,
            train_adj[:n_plot],
            train_feat[:n_plot],
            train_qed[:n_plot],
        )

        # Generated molecule grid
        plot_generated_grid(generated)

        # QED histogram
        plot_property_histogram(generated, real_qed=train_qed)

        # Latent interpolation between two random training SMILES
        # (requires the CSV to have a 'smiles' column accessible)
        try:
            import pandas as pd
            df = pd.read_csv(args.data)
            smi_a = df["smiles"].iloc[0]
            smi_b = df["smiles"].iloc[100]
            print(f"\nInterpolating between:\n  A: {smi_a}\n  B: {smi_b}")
            interp_mols = model.interpolate(smi_a, smi_b, steps=8)
            plot_interpolation(interp_mols)
        except Exception as e:
            print(f"  (Interpolation skipped: {e})")

    print("\nDone ✓")


if __name__ == "__main__":
    main()