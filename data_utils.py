"""
data_utils.py
-------------
Utilities for converting SMILES strings to graph tensors and back,
and for loading / splitting the dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from config import (
    NUM_ATOMS, ATOM_DIM, BOND_DIM,
    atom_mapping, bond_mapping,
    DATA_PATH,
)

# Silence RDKit warnings globally when this module is imported
RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# Graph <-> SMILES conversion
# ---------------------------------------------------------------------------

def smiles_to_graph(
    smiles: str,
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Convert a SMILES string to (adjacency, features) numpy arrays.

    adjacency : float32 array of shape (BOND_DIM, NUM_ATOMS, NUM_ATOMS)
        Channels-first bond-type adjacency tensor.
        Last channel = "no bond".
    features  : float32 array of shape (NUM_ATOMS, ATOM_DIM)
        One-hot encoded atom types.
        Last column = "no atom".

    Returns (None, None) if the SMILES cannot be parsed.
    """
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None, None

    adjacency = np.zeros((BOND_DIM, NUM_ATOMS, NUM_ATOMS), dtype="float32")
    features  = np.zeros((NUM_ATOMS, ATOM_DIM),             dtype="float32")

    for atom in molecule.GetAtoms():
        i = atom.GetIdx()
        if i >= NUM_ATOMS:
            # Molecule is larger than our maximum - skip
            return None, None
        atom_type_idx = atom_mapping[atom.GetSymbol()]
        features[i] = np.eye(ATOM_DIM)[atom_type_idx]

        for neighbor in atom.GetNeighbors():
            j = neighbor.GetIdx()
            if j >= NUM_ATOMS:
                continue
            bond = molecule.GetBondBetweenAtoms(i, j)
            bond_type_idx = bond_mapping[bond.GetBondType().name]
            adjacency[bond_type_idx, [i, j], [j, i]] = 1

    # Mark "no bond" positions in the last channel
    adjacency[-1, np.sum(adjacency, axis=0) == 0] = 1
    # Mark "no atom" positions in the last column
    features[np.where(np.sum(features, axis=1) == 0)[0], -1] = 1

    return adjacency, features


def graph_to_molecule(graph: list[np.ndarray]) -> Chem.Mol | None:
    """Reconstruct an RDKit molecule from (adjacency, features) arrays.

    Returns None if the resulting molecule fails RDKit sanitization.
    """
    adjacency, features = graph
    molecule = Chem.RWMol()

    # Identify valid atoms: not "no-atom" dummy and has at least one bond
    keep_idx = np.where(
        (np.argmax(features, axis=1) != ATOM_DIM - 1)
        & (np.sum(adjacency[:-1], axis=(0, 1)) != 0)
    )[0]
    features  = features[keep_idx]
    adjacency = adjacency[:, keep_idx, :][:, :, keep_idx]

    # Add atoms
    for atom_type_idx in np.argmax(features, axis=1):
        atom = Chem.Atom(atom_mapping[atom_type_idx])
        molecule.AddAtom(atom)

    # Add bonds (upper triangle only to avoid duplicates)
    (bonds_ij, atoms_i, atoms_j) = np.where(np.triu(adjacency) == 1)
    for bond_ij, atom_i, atom_j in zip(bonds_ij, atoms_i, atoms_j):
        if atom_i == atom_j or bond_ij == BOND_DIM - 1:
            continue
        bond_type = bond_mapping[bond_ij]
        molecule.AddBond(int(atom_i), int(atom_j), bond_type)

    flag = Chem.SanitizeMol(molecule, catchErrors=True)
    if flag != Chem.SanitizeFlags.SANITIZE_NONE:
        return None

    return molecule


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_dataset(
    path: str = DATA_PATH,
    train_frac: float = 0.75,
    n_samples: int = 8000,
    random_state: int = 42,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
]:
    """Load a CSV with 'smiles' and 'qed' columns, build graph tensors.

    Returns
    -------
    (train_adjacency, train_features, train_qed,
     val_adjacency,   val_features,   val_qed)
    """
    df = pd.read_csv(path)
    df = df.dropna(subset=["smiles", "qed"]).reset_index(drop=True)

    train_df = df.sample(frac=train_frac, random_state=random_state)
    train_df = train_df.reset_index(drop=True)
    val_df   = df.drop(train_df.index).reset_index(drop=True)

    def _build_tensors(
        source_df: pd.DataFrame, limit: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        adj_list, feat_list, qed_list = [], [], []
        for idx in range(min(limit, len(source_df))):
            adj, feat = smiles_to_graph(source_df.loc[idx, "smiles"])
            if adj is None:
                continue
            adj_list.append(adj)
            feat_list.append(feat)
            qed_list.append(source_df.loc[idx, "qed"])
        return (
            np.array(adj_list,  dtype="float32"),
            np.array(feat_list, dtype="float32"),
            np.array(qed_list,  dtype="float32"),
        )

    print(f"Building training tensors  ({min(n_samples, len(train_df))} samples)…")
    train_adj, train_feat, train_qed = _build_tensors(train_df, n_samples)

    val_limit = max(1, int(n_samples * (1 - train_frac) / train_frac))
    print(f"Building validation tensors ({min(val_limit, len(val_df))} samples)…")
    val_adj, val_feat, val_qed = _build_tensors(val_df, val_limit)

    print(
        f"Dataset ready — train: {len(train_qed)}, val: {len(val_qed)}"
    )
    return train_adj, train_feat, train_qed, val_adj, val_feat, val_qed


# ---------------------------------------------------------------------------
# Molecule quality evaluation
# ---------------------------------------------------------------------------

def evaluate_generated_molecules(
    molecules: list[Chem.Mol | None],
) -> dict[str, float]:
    """Compute validity, uniqueness, and novelty rates for a generated batch.

    Parameters
    ----------
    molecules : list of RDKit Mol objects (None entries = invalid)

    Returns
    -------
    dict with keys 'validity', 'uniqueness', 'n_valid'
    """
    valid = [m for m in molecules if m is not None]
    smiles_set = set()
    for mol in valid:
        smi = Chem.MolToSmiles(mol, isomericSmiles=False)
        smiles_set.add(smi)

    n_total  = len(molecules)
    n_valid  = len(valid)
    n_unique = len(smiles_set)

    validity   = n_valid  / n_total  if n_total  > 0 else 0.0
    uniqueness = n_unique / n_valid  if n_valid  > 0 else 0.0

    return {
        "n_total":    n_total,
        "n_valid":    n_valid,
        "n_unique":   n_unique,
        "validity":   validity,
        "uniqueness": uniqueness,
    }