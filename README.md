# 🧪 Molecular VAE — Graph-Based Drug Discovery

A **Variational Autoencoder** that learns a continuous latent representation
of drug-like molecules from their graph structure, enabling:

- **Generation** of novel, valid molecules by sampling the latent prior
- **Optimisation** of molecular properties (QED) via latent-space navigation
- **Interpolation** between two molecules through chemical space
- **Visualisation** of how drug-likeness is organised in latent space

---

## Project Structure

```
molgen_vae/
├── config.py        ← All hyperparameters, atom/bond vocabularies, paths
├── data_utils.py    ← SMILES ↔ graph tensors, dataset loading, quality eval
├── layers.py        ← RelationalGraphConvLayer, Sampling (VAE trick)
├── model.py         ← Encoder, Decoder, MoleculeGenerator (Keras Model)
├── visualize.py     ← Latent space, training curves, molecule grids, QED histograms
├── train.py         ← Main training + evaluation pipeline
└── README.md
```

---

## Architecture

```
SMILES
  │
  ▼
smiles_to_graph()
  │
  ├─ adjacency  (BOND_DIM × N × N)   ─┐
  └─ features   (N × ATOM_DIM)        │
                                       ▼
                              ┌────────────────┐
                              │    ENCODER     │
                              │  RGCL × k      │
                              │  GlobalAvgPool │
                              │  Dense blocks  │
                              └──────┬─────────┘
                                     │  z_mean, log_var
                                     ▼
                              ┌────────────────┐
                              │   SAMPLING     │  z ~ N(μ, σ²)
                              └──────┬─────────┘
                                     │  z  (LATENT_DIM,)
                                     ▼
                              ┌────────────────┐
                              │    DECODER     │
                              │  Dense(tanh)   │
                              │  → adjacency   │
                              │  → features    │
                              └──────┬─────────┘
                                     │
                                     ▼
                            graph_to_molecule()
                                     │
                                     ▼
                              RDKit Mol object
```

### Loss

```
L = KL divergence
  + Binary cross-entropy (QED prediction)
  + Categorical cross-entropy (adjacency reconstruction)
  + Categorical cross-entropy (feature reconstruction)
  + Gradient penalty (Lipschitz regularisation)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install tensorflow rdkit pandas numpy matplotlib
```

### 2. Prepare data

Your CSV needs two columns:

| smiles | qed |
|--------|-----|
| CC(=O)Oc1ccccc1C(=O)O | 0.55 |
| … | … |

A good free source: [ZINC dataset](https://zinc.docking.org/)

### 3. Train

```bash
python train.py --data data/molecules.csv --epochs 10 --n 8000
```

Options:
```
--data    path to CSV file          [data/molecules.csv]
--epochs  training epochs           [10]
--batch   batch size                [100]
--n       max training samples      [8000]
--gen     molecules to generate     [100]
--no-plot skip all visualisations
```

### 4. Outputs

| File | Description |
|------|-------------|
| `results/training_curves.png` | Train / val loss over epochs |
| `results/latent_space.png` | 2-D latent scatter coloured by QED |
| `results/generated_molecules.png` | Grid of generated molecules |
| `results/qed_histogram.png` | QED distribution: generated vs training |
| `results/interpolation.png` | Latent-space path between two molecules |
| `results/training_log.csv` | Per-epoch loss values |
| `checkpoints/final.weights.h5` | Saved model weights |

---

## Enhancements Over Original

| Feature | Details |
|---------|---------|
| **Validation split** | `load_dataset()` returns train + val tensors; `test_step` tracks val loss |
| **Callbacks** | `ModelCheckpoint`, `ReduceLROnPlateau`, `EarlyStopping`, `CSVLogger` |
| **Interpolation** | `model.interpolate(smi_a, smi_b, steps)` walks the latent path |
| **Molecule QC** | `evaluate_generated_molecules()` reports validity & uniqueness % |
| **QED histogram** | Visual comparison of generated vs training QED distributions |
| **Dark-themed plots** | Consistent, publication-ready style across all figures |
| **Robust graph parsing** | `smiles_to_graph` returns `(None, None)` on parse failure; loader skips bad rows |
| **CLI** | `train.py` accepts arguments; works headless with `--no-plot` |

---

## Key Concepts

**Relational Graph Convolution (RGCL)** — Each bond type (single, double,
triple, aromatic) has its own weight matrix.  Neighbour messages are
aggregated per bond type then summed, giving the model bond-aware
representations.

**Reparameterisation trick** — Rather than sampling z ~ N(μ, σ²) directly
(not differentiable), we sample ε ~ N(0, I) and compute z = μ + ε·σ.
Gradients flow through μ and σ.

**Gradient penalty** — Interpolated molecules are fed forward; gradients of
the property head with respect to the interpolated graphs are penalised for
having norms far from 1, encouraging a smooth latent landscape.