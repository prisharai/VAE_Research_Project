"""
visualize.py
------------
All visualisation helpers for the Molecular VAE project.

  plot_latent_space       – 2-D scatter of z_mean coloured by QED
  plot_training_curves    – loss vs epoch
  plot_generated_grid     – grid of generated molecule images
  plot_interpolation      – strip of molecules along a latent path
  plot_property_histogram – histogram of QED for generated vs real
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from rdkit import Chem
from rdkit.Chem import Draw, Descriptors
from rdkit.Chem.Draw import MolsToGridImage

from config import RESULTS_DIR

os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
_CMAP   = "plasma"
_BG     = "#0d0d0d"
_FG     = "#f0f0f0"
_ACCENT = "#e040fb"

def _apply_dark_style(ax, fig):
    fig.patch.set_facecolor(_BG)
    ax.set_facecolor(_BG)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")
    ax.tick_params(colors=_FG, labelsize=9)
    ax.xaxis.label.set_color(_FG)
    ax.yaxis.label.set_color(_FG)
    ax.title.set_color(_FG)


# ---------------------------------------------------------------------------
# Latent space
# ---------------------------------------------------------------------------

def plot_latent_space(
    vae,
    adjacency: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
    save: bool = True,
    filename: str = "latent_space.png",
) -> plt.Figure:
    """2-D scatter of the first two latent dimensions, coloured by QED."""
    z_mean, _ = vae.encoder.predict([adjacency, features], verbose=0)

    fig, ax = plt.subplots(figsize=(10, 8))
    _apply_dark_style(ax, fig)

    sc = ax.scatter(
        z_mean[:, 0], z_mean[:, 1],
        c=labels, cmap=_CMAP, alpha=0.75, s=20,
        norm=Normalize(vmin=0, vmax=1),
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("QED score", color=_FG)
    cbar.ax.yaxis.set_tick_params(color=_FG)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=_FG)

    ax.set_xlabel("z[0]")
    ax.set_ylabel("z[1]")
    ax.set_title("Latent Space (coloured by QED)", fontsize=14, fontweight="bold")

    if save:
        path = os.path.join(RESULTS_DIR, filename)
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=_BG)
        print(f"  Saved → {path}")
    return fig


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(
    history,
    save: bool = True,
    filename: str = "training_curves.png",
) -> plt.Figure:
    """Plot train (and optionally val) loss over epochs."""
    hist = history.history

    fig, ax = plt.subplots(figsize=(9, 5))
    _apply_dark_style(ax, fig)

    epochs = range(1, len(hist["loss"]) + 1)
    ax.plot(epochs, hist["loss"], color=_ACCENT, linewidth=2, label="Train loss")

    if "val_loss" in hist:
        ax.plot(
            epochs, hist["val_loss"],
            color="#40c4ff", linewidth=2, linestyle="--", label="Val loss",
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training / Validation Loss", fontsize=13, fontweight="bold")
    legend = ax.legend(facecolor="#1a1a1a", edgecolor="#444", labelcolor=_FG)

    if save:
        path = os.path.join(RESULTS_DIR, filename)
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=_BG)
        print(f"  Saved → {path}")
    return fig


# ---------------------------------------------------------------------------
# Generated molecule grid
# ---------------------------------------------------------------------------

def plot_generated_grid(
    molecules: list,
    n_cols: int = 5,
    mol_size: tuple[int, int] = (300, 300),
    save: bool = True,
    filename: str = "generated_molecules.png",
) -> None:
    """Render a grid of valid generated molecules and save as PNG."""
    valid = [m for m in molecules if m is not None]
    if not valid:
        print("  No valid molecules to plot.")
        return

    # Limit to first n_cols * 4 for a tidy grid
    valid = valid[: n_cols * 4]
    n_rows = (len(valid) + n_cols - 1) // n_cols

    img = MolsToGridImage(
        valid,
        molsPerRow=n_cols,
        subImgSize=mol_size,
        returnPNG=False,
    )
    path = os.path.join(RESULTS_DIR, filename)
    img.save(path)
    print(f"  Saved → {path}  ({len(valid)} valid molecules shown)")


# ---------------------------------------------------------------------------
# Latent interpolation strip
# ---------------------------------------------------------------------------

def plot_interpolation(
    molecules: list,
    save: bool = True,
    filename: str = "interpolation.png",
) -> None:
    """Render molecules along a latent interpolation path as a horizontal strip."""
    valid_mols  = [m if m is not None else Chem.MolFromSmiles("C") for m in molecules]

    img = MolsToGridImage(
        valid_mols,
        molsPerRow=len(valid_mols),
        subImgSize=(250, 250),
        returnPNG=False,
    )
    path = os.path.join(RESULTS_DIR, filename)
    img.save(path)
    print(f"  Saved → {path}  (interpolation strip with {len(molecules)} steps)")


# ---------------------------------------------------------------------------
# QED histogram
# ---------------------------------------------------------------------------

def plot_property_histogram(
    generated_molecules: list,
    real_qed: np.ndarray | None = None,
    save: bool = True,
    filename: str = "qed_histogram.png",
) -> plt.Figure:
    """Histogram of QED scores for generated vs (optionally) real molecules."""
    from rdkit.Chem import QED as rdkit_qed

    gen_qeds = []
    for mol in generated_molecules:
        if mol is not None:
            try:
                gen_qeds.append(rdkit_qed.qed(mol))
            except Exception:
                pass

    fig, ax = plt.subplots(figsize=(9, 5))
    _apply_dark_style(ax, fig)

    bins = np.linspace(0, 1, 30)
    ax.hist(
        gen_qeds, bins=bins, alpha=0.8,
        color=_ACCENT, edgecolor="#1a1a1a", label=f"Generated (n={len(gen_qeds)})",
    )
    if real_qed is not None:
        ax.hist(
            real_qed, bins=bins, alpha=0.5,
            color="#40c4ff", edgecolor="#1a1a1a", label=f"Training set (n={len(real_qed)})",
        )

    ax.set_xlabel("QED score")
    ax.set_ylabel("Count")
    ax.set_title("QED Distribution: Generated vs Training", fontsize=13, fontweight="bold")
    legend = ax.legend(facecolor="#1a1a1a", edgecolor="#444", labelcolor=_FG)

    if save:
        path = os.path.join(RESULTS_DIR, filename)
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=_BG)
        print(f"  Saved → {path}")
    return fig