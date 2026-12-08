"""Shared molecular standardization, featurization, and substructure attribution."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

MORGAN_RADIUS = 2
MORGAN_N_BITS = 2048
DESCRIPTOR_NAMES = ["MW", "logP", "TPSA", "HBD", "HBA"]
FEATURE_NAMES = [f"FP_{i}" for i in range(MORGAN_N_BITS)] + DESCRIPTOR_NAMES

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS,
    fpSize=MORGAN_N_BITS,
)


def parse_and_standardize(smiles: str) -> Optional[Chem.Mol]:
    """Parse SMILES, keep largest fragment, and sanitize. Returns None if invalid."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    try:
        chooser = rdMolStandardize.LargestFragmentChooser()
        mol = chooser.choose(mol)
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None


def compute_descriptors(mol: Chem.Mol) -> dict[str, float]:
    """Compute the 5 RDKit physicochemical descriptors."""
    return {
        "MW": float(Descriptors.MolWt(mol)),
        "logP": float(Descriptors.MolLogP(mol)),
        "TPSA": float(rdMolDescriptors.CalcTPSA(mol)),
        "HBD": float(rdMolDescriptors.CalcNumHBD(mol)),
        "HBA": float(rdMolDescriptors.CalcNumHBA(mol)),
    }


def compute_morgan_fp(mol: Chem.Mol) -> tuple[np.ndarray, dict[int, tuple[tuple[int, int], ...]]]:
    """Compute 2048-bit Morgan fingerprint (r=2) and return bit-info map."""
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    fp = _MORGAN_GEN.GetFingerprintAsNumPy(mol, additionalOutput=ao)
    bit_info = ao.GetBitInfoMap()
    return fp.astype(np.float32), bit_info


def featurize_mol(mol: Chem.Mol) -> np.ndarray:
    """Return 2053-dim feature vector: 2048 Morgan bits + 5 RDKit descriptors."""
    fp, _ = compute_morgan_fp(mol)
    desc = compute_descriptors(mol)
    desc_arr = np.array([desc[k] for k in DESCRIPTOR_NAMES], dtype=np.float32)
    return np.concatenate([fp, desc_arr])


def get_murcko_scaffold(mol: Chem.Mol) -> str:
    """Return canonical Bemis-Murcko scaffold SMILES for scaffold splitting."""
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return scaffold if scaffold else Chem.MolToSmiles(mol, isomericSmiles=False)
    except Exception:
        return Chem.MolToSmiles(mol, isomericSmiles=False)


def lipinski_profile(desc: dict[str, float]) -> dict[str, Any]:
    """Evaluate Lipinski Rule of 5 and return structured summary."""
    rules = {
        "MW <= 500": desc["MW"] <= 500.0,
        "logP <= 5": desc["logP"] <= 5.0,
        "HBD <= 5": desc["HBD"] <= 5.0,
        "HBA <= 10": desc["HBA"] <= 10.0,
    }
    violations = sum(1 for ok in rules.values() if not ok)
    return {
        "descriptors": desc,
        "rules": rules,
        "violations": violations,
        "passes_ro5": violations <= 1,
    }


def extract_substructure_smarts(
    mol: Chem.Mol,
    bit_info: dict[int, tuple[tuple[int, int], ...]],
    bit_id: int,
    min_radius: int = 2,
    min_heavy_atoms: int = 4,
) -> Optional[dict[str, Any]]:
    """Extract a SMILES fragment and atom indices for a Morgan bit meeting size criteria.

    Only returns fragments where radius >= min_radius or heavy_atoms >= min_heavy_atoms.
    """
    if bit_id not in bit_info or not bit_info[bit_id]:
        return None

    best_entry: Optional[dict[str, Any]] = None
    all_highlight_atoms: set[int] = set()

    for atom_idx, radius in bit_info[bit_id]:
        if radius == 0:
            heavy_atoms = 1
            env_atoms = [int(atom_idx)]
            frag_smiles = mol.GetAtomWithIdx(atom_idx).GetSymbol()
        else:
            env = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom_idx)
            if not env:
                heavy_atoms = 1
                env_atoms = [int(atom_idx)]
                frag_smiles = mol.GetAtomWithIdx(atom_idx).GetSymbol()
            else:
                amap: dict[int, int] = {}
                submol = Chem.PathToSubmol(mol, env, atomMap=amap)
                if submol is None:
                    continue
                heavy_atoms = int(submol.GetNumHeavyAtoms())
                env_atoms = [int(a) for a in amap.keys()]
                frag_smiles = Chem.MolToSmiles(submol, canonical=True) or mol.GetAtomWithIdx(atom_idx).GetSymbol()

        if radius < min_radius and heavy_atoms < min_heavy_atoms:
            continue

        all_highlight_atoms.update(env_atoms)
        if best_entry is None or heavy_atoms > best_entry["heavy_atoms"]:
            best_entry = {
                "bit_id": int(bit_id),
                "radius": int(radius),
                "heavy_atoms": heavy_atoms,
                "center_atom": mol.GetAtomWithIdx(atom_idx).GetSymbol(),
                "fragment_smiles": frag_smiles,
            }

    if best_entry is None:
        return None

    best_entry["highlight_atoms"] = sorted(all_highlight_atoms)
    return best_entry

