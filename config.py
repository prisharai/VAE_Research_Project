"""
config.py
---------
All global constants, hyperparameters, and atom/bond mappings for the
Molecular VAE project.  Import from here rather than hard-coding values
scattered across multiple files.
"""

import ast
from rdkit.Chem import BondType

# ---------------------------------------------------------------------------
# Atom vocabulary
# ---------------------------------------------------------------------------
_SMILE_CHARSET_STR = '["C", "B", "F", "I", "H", "O", "N", "S", "P", "Cl", "Br"]'
SMILE_CHARSET: list[str] = ast.literal_eval(_SMILE_CHARSET_STR)

SMILE_to_index: dict[str, int] = {c: i for i, c in enumerate(SMILE_CHARSET)}
index_to_SMILE: dict[int, str] = {i: c for i, c in enumerate(SMILE_CHARSET)}

# Unified mapping: symbol -> index AND index -> symbol
atom_mapping: dict = {**SMILE_to_index, **index_to_SMILE}

# ---------------------------------------------------------------------------
# Bond vocabulary
# ---------------------------------------------------------------------------
bond_mapping: dict = {
    "SINGLE": 0,
    "DOUBLE": 1,
    "TRIPLE": 2,
    "AROMATIC": 3,
    0: BondType.SINGLE,
    1: BondType.DOUBLE,
    2: BondType.TRIPLE,
    3: BondType.AROMATIC,
}

# ---------------------------------------------------------------------------
# Molecule / graph dimensions
# ---------------------------------------------------------------------------
NUM_ATOMS: int = 120          # Maximum number of atoms per molecule
ATOM_DIM: int = len(SMILE_CHARSET)   # Number of atom types
BOND_DIM: int = 4 + 1         # 4 bond types + 1 "no bond" channel
LATENT_DIM: int = 435         # Latent space dimensionality

# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE: int = 100
EPOCHS: int = 10
VAE_LR: float = 1e-6
DROPOUT_RATE: float = 0.1

# ---------------------------------------------------------------------------
# Architecture sizes
# ---------------------------------------------------------------------------
ENCODER_GCONV_UNITS: list[int] = [9]
ENCODER_DENSE_UNITS: list[int] = [1024, 1024, 1024, 512, 512]
DECODER_DENSE_UNITS: list[int] = [512, 512, 1024, 1024]

# ---------------------------------------------------------------------------
# I/O paths
# ---------------------------------------------------------------------------
DATA_PATH: str = "data/molecules.csv"          # expects "smiles" and "qed" columns
CHECKPOINT_DIR: str = "checkpoints"
RESULTS_DIR: str = "results"