"""Fetch and curate Candida albicans bioactivity data (MIC/IC50) from ChEMBL or a local CSV."""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

T = TypeVar("T")

DEFAULT_CACHE_PATH = Path(".chembl_cache/candida_albicans_target_batch_activities.jsonl")
MIN_CLASS_WARNING_THRESHOLD = 100
ORGANISM_QUERY_TEXT = "candida albicans"
TARGET_BATCH_SIZE = 20

# Unit conversion factors to ug/mL for mass-concentration units
MASS_UNIT_FACTORS: dict[str, float] = {
    "ug.mL-1": 1.0,
    "ug/mL": 1.0,
    "µg/mL": 1.0,
    "ug ml-1": 1.0,
    "mg.mL-1": 1000.0,
    "mg/mL": 1000.0,
    "ng.mL-1": 0.001,
    "ng/mL": 0.001,
    "g.L-1": 1000.0,
    "g/L": 1000.0,
    "mg.L-1": 1.0,
    "mg/L": 1.0,
    "ug.L-1": 0.001,
    "ug/L": 0.001,
}

# Molar concentration units (converted using molecular weight: ug/mL = value * MW * factor)
MOLAR_UNIT_FACTORS: dict[str, float] = {
    "M": 1000.0,
    "mM": 1.0,
    "uM": 1e-3,
    "µM": 1e-3,
    "umol.L-1": 1e-3,
    "nM": 1e-6,
    "nmol.L-1": 1e-6,
    "pM": 1e-9,
}

ACTIVE_THRESHOLD_UG_ML = 16.0

CHEMBL_FIELDS = [
    "activity_id",
    "molecule_chembl_id",
    "canonical_smiles",
    "standard_type",
    "standard_relation",
    "standard_value",
    "standard_units",
    "target_organism",
    "assay_organism",
]


def _is_non_retryable_error(exc: Exception) -> bool:
    """Return True for HTTP 400 / bad-request errors that must fail immediately."""
    resp = getattr(exc, "response", None)
    status_code = getattr(resp, "status_code", None)
    if isinstance(status_code, int) and status_code == 400:
        return True
    err_name = type(exc).__name__.lower()
    if "badrequest" in err_name:
        return True
    msg = str(exc).lower()
    if "not an allowed filter" in msg or "status 400" in msg or "400 client error" in msg:
        return True
    return False


def _retry_with_backoff(
    fn: Callable[[], T],
    max_retries: int = 5,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    desc: str = "operation",
) -> T:
    """Execute `fn` with exponential backoff on 5xx/connection errors; fail immediately on HTTP 400."""
    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            if _is_non_retryable_error(exc):
                logger.error("%s failed with HTTP 400 / bad request (not retrying): %s", desc, exc)
                raise
            last_err = exc
            if attempt >= max_retries:
                break
            delay = min(max_delay, base_delay * (2**attempt)) + random.uniform(0.0, 1.0)
            logger.warning(
                "%s failed (attempt %d/%d): %s. Retrying in %.1fs...",
                desc,
                attempt + 1,
                max_retries + 1,
                exc,
                delay,
            )
            time.sleep(delay)
    raise RuntimeError(f"{desc} failed after {max_retries + 1} attempts.") from last_err


def standardize_smiles(smiles: str) -> Optional[tuple[str, float]]:
    """Standardize a SMILES string by keeping the largest fragment and canonicalizing.

    Returns (canonical_smiles, mol_weight) or None if invalid.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None

    try:
        chooser = rdMolStandardize.LargestFragmentChooser()
        mol = chooser.choose(mol)
        Chem.SanitizeMol(mol)
        canon_smiles = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
        if not canon_smiles:
            return None
        mw = float(Descriptors.MolWt(mol))
        return canon_smiles, mw
    except Exception:
        return None


def convert_to_ug_ml(value: float, unit: str, mw: float) -> Optional[float]:
    """Convert MIC/IC50 concentration value to ug/mL."""
    if unit is None or not isinstance(unit, str):
        return None
    u = unit.strip()
    if u in MASS_UNIT_FACTORS:
        return value * MASS_UNIT_FACTORS[u]
    if u in MOLAR_UNIT_FACTORS:
        return value * mw * MOLAR_UNIT_FACTORS[u]
    return None


def _load_checkpoint(cache_path: Path) -> tuple[list[dict], dict[str, Any]]:
    """Load previously checkpointed JSONL records and per-query metadata."""
    meta_path = cache_path.with_suffix(".meta.json")
    records: list[dict] = []
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    meta: dict[str, Any] = {"targets": [], "queries": {}}
    if meta_path.exists():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = {
                    "targets": loaded.get("targets", []),
                    "queries": loaded.get("queries", {}),
                }
        except Exception:
            meta = {"targets": [], "queries": {}}
    return records, meta


def _save_meta(cache_path: Path, meta: dict[str, Any]) -> None:
    """Persist per-query checkpoint metadata."""
    meta_path = cache_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _dedupe_raw_records(records: list[dict]) -> list[dict]:
    """Deduplicate raw ChEMBL activity records by activity_id when present."""
    seen_ids: set[Any] = set()
    deduped: list[dict] = []
    for rec in records:
        act_id = rec.get("activity_id")
        if act_id is not None:
            if act_id in seen_ids:
                continue
            seen_ids.add(act_id)
        deduped.append(rec)
    return deduped


def fetch_matching_targets(
    target_client: Any,
    max_retries: int = 5,
) -> list[dict[str, str]]:
    """Fetch all ChEMBL targets matching organism__icontains='candida albicans'."""
    def _fetch() -> list[dict[str, str]]:
        q = target_client.filter(organism__icontains=ORGANISM_QUERY_TEXT).only(
            ["target_chembl_id", "organism"]
        )
        return [
            {
                "target_chembl_id": str(t["target_chembl_id"]),
                "organism": str(t.get("organism") or ""),
            }
            for t in q
            if t.get("target_chembl_id")
        ]

    targets = _retry_with_backoff(
        _fetch,
        max_retries=max_retries,
        desc="ChEMBL target lookup (organism__icontains='candida albicans')",
    )
    print(f"Found {len(targets)} matching ChEMBL targets:")
    for t in targets:
        print(f"  - {t['target_chembl_id']}: {t['organism']}")
    return targets


def fetch_chembl_activities(
    max_records: Optional[int] = None,
    page_size: int = 500,
    target_batch_size: int = TARGET_BATCH_SIZE,
    cache_path: Path = DEFAULT_CACHE_PATH,
    max_retries: int = 5,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Query ChEMBL via batched target_chembl_id__in + exact target_organism='Candida albicans'."""
    records: list[dict] = []
    meta: dict[str, Any] = {"targets": [], "queries": {}}

    if use_cache:
        records, meta = _load_checkpoint(cache_path)
        if records:
            logger.info("Loaded %d checkpointed records from %s", len(records), cache_path)
        if meta.get("targets") and meta.get("queries"):
            all_complete = all(
                q_state.get("complete", False) for q_state in meta["queries"].values()
            )
            if all_complete or (max_records is not None and len(records) >= max_records):
                logger.info("Using cached ChEMBL records (all_complete=%s).", all_complete)
                unique_records = _dedupe_raw_records(records)
                return pd.DataFrame(
                    unique_records[:max_records] if max_records is not None else unique_records
                )

    def _init_clients():
        from chembl_webresource_client.new_client import new_client

        return new_client.target, new_client.activity

    target_client, activity_client = _retry_with_backoff(
        _init_clients,
        max_retries=max_retries,
        desc="ChEMBL client initialization",
    )

    if meta.get("targets"):
        targets = meta["targets"]
        print(f"Using {len(targets)} cached ChEMBL targets:")
        for t in targets:
            print(f"  - {t['target_chembl_id']}: {t['organism']}")
    else:
        targets = fetch_matching_targets(target_client, max_retries=max_retries)
        meta["targets"] = targets
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        _save_meta(cache_path, meta)

    target_ids = [t["target_chembl_id"] for t in targets]
    query_specs: list[tuple[str, dict[str, Any]]] = []
    for batch_idx in range(0, len(target_ids), target_batch_size):
        batch = target_ids[batch_idx : batch_idx + target_batch_size]
        query_specs.append((f"target_batch_{batch_idx // target_batch_size}", {"target_chembl_id__in": batch}))

    # Keep exact target_organism="Candida albicans" as an additional source
    query_specs.append(("exact_target_organism", {"target_organism": "Candida albicans"}))

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    with cache_path.open("a", encoding="utf-8") as fh:
        for q_name, org_filter in query_specs:
            q_state = meta.setdefault("queries", {}).setdefault(
                q_name, {"offset": 0, "complete": False}
            )
            if q_state.get("complete", False):
                logger.info("Skipping completed cached query '%s'.", q_name)
                continue
            if max_records is not None and len(records) >= max_records:
                break

            logger.info("Querying ChEMBL (%s)...", q_name)
            query = activity_client.filter(
                **org_filter,
                standard_type__in=["MIC", "IC50"],
                standard_value__isnull=False,
                canonical_smiles__isnull=False,
            ).only(CHEMBL_FIELDS)

            offset = int(q_state.get("offset", 0))
            while True:
                if max_records is not None and len(records) >= max_records:
                    break
                remaining = None if max_records is None else max_records - len(records)
                limit = page_size if remaining is None else min(page_size, remaining)
                end = offset + limit

                page = _retry_with_backoff(
                    lambda q=query, s=offset, e=end: list(q[s:e]),
                    max_retries=max_retries,
                    desc=f"ChEMBL {q_name} page fetch [{offset}:{end}]",
                )
                if not page:
                    q_state["complete"] = True
                    _save_meta(cache_path, meta)
                    break

                for rec in page:
                    fh.write(json.dumps(rec) + "\n")
                    records.append(rec)
                fh.flush()

                offset += len(page)
                q_state["offset"] = offset
                if len(page) < limit:
                    q_state["complete"] = True
                _save_meta(cache_path, meta)
                logger.info(
                    "Checkpointed %d records for '%s' (total cached: %d)...",
                    offset,
                    q_name,
                    len(records),
                )

                if q_state["complete"]:
                    break

    unique_records = _dedupe_raw_records(records)
    logger.info(
        "Total raw ChEMBL records fetched: %d (%d unique activity_id rows)",
        len(records),
        len(unique_records),
    )
    return pd.DataFrame(unique_records)


def load_chembl_csv(csv_path: Path) -> pd.DataFrame:
    """Load a manually exported ChEMBL bioactivity CSV and normalize its schema."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path, sep=None, engine="python")
    if df.empty:
        raise ValueError(f"Input CSV is empty: {csv_path}")

    norm_map = {col: str(col).strip().lower().replace(" ", "_").replace("-", "_") for col in df.columns}
    df = df.rename(columns=norm_map)

    alias_map = {
        "smiles": "canonical_smiles",
        "molecule_smiles": "canonical_smiles",
        "type": "standard_type",
        "relation": "standard_relation",
        "value": "standard_value",
        "units": "standard_units",
        "organism": "target_organism",
    }
    for src, dst in alias_map.items():
        if src in df.columns and dst not in df.columns:
            df = df.rename(columns={src: dst})

    required = {"canonical_smiles", "standard_value", "standard_units"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            f"Manual CSV is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    if "standard_type" in df.columns:
        df["standard_type"] = df["standard_type"].astype(str).str.strip()
        df = df[df["standard_type"].str.upper().isin({"MIC", "IC50"})]
    else:
        df["standard_type"] = "MIC"

    if "standard_relation" not in df.columns:
        df["standard_relation"] = "="

    org_cols = [c for c in ("target_organism", "assay_organism") if c in df.columns]
    if org_cols:
        ca_mask = pd.Series(False, index=df.index)
        for c in org_cols:
            ca_mask = ca_mask | df[c].astype(str).str.contains(ORGANISM_QUERY_TEXT, case=False, na=False)
        if ca_mask.any():
            df = df[ca_mask]

    logger.info("Loaded %d filtered MIC/IC50 rows from %s", len(df), csv_path)
    return df.reset_index(drop=True)


def _resolve_source_organism(assay_org: Any, target_org: Any) -> str:
    """Pick the most informative Candida albicans organism/strain label."""
    assay_str = "" if pd.isna(assay_org) else str(assay_org).strip()
    target_str = "" if pd.isna(target_org) else str(target_org).strip()

    if assay_str and ORGANISM_QUERY_TEXT in assay_str.lower():
        return assay_str
    if target_str and ORGANISM_QUERY_TEXT in target_str.lower():
        return target_str
    return assay_str or target_str or "Candida albicans"


def curate_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean, convert units, standardize SMILES, label, and deduplicate."""
    if raw_df.empty:
        raise ValueError("No records provided for curation.")

    cleaned_rows: list[dict] = []
    smiles_cache: dict[str, Optional[tuple[str, float]]] = {}

    for row in raw_df.itertuples(index=False):
        raw_smi = getattr(row, "canonical_smiles", None)
        raw_val = getattr(row, "standard_value", None)
        raw_unit = getattr(row, "standard_units", None)
        rel = getattr(row, "standard_relation", "=")
        std_type = getattr(row, "standard_type", "MIC")
        assay_org = getattr(row, "assay_organism", None)
        target_org = getattr(row, "target_organism", None)

        if pd.isna(raw_smi) or pd.isna(raw_val) or pd.isna(raw_unit):
            continue

        raw_smi_str = str(raw_smi).strip()
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(val) or val <= 0:
            continue

        if raw_smi_str not in smiles_cache:
            smiles_cache[raw_smi_str] = standardize_smiles(raw_smi_str)
        std_res = smiles_cache[raw_smi_str]
        if std_res is None:
            continue

        canon_smi, mw = std_res
        ug_ml = convert_to_ug_ml(val, str(raw_unit), mw)
        if ug_ml is None or not np.isfinite(ug_ml) or ug_ml <= 0:
            continue

        rel_str = "=" if pd.isna(rel) else str(rel).strip().strip("'\"")
        # Keep exact/upper-bounded values, and lower-bounded values only when unambiguously Inactive
        if rel_str in {"=", "<=", "<"}:
            pass
        elif rel_str in {">", ">="} and ug_ml > ACTIVE_THRESHOLD_UG_ML:
            pass
        else:
            continue

        cleaned_rows.append(
            {
                "smiles": canon_smi,
                "mic_ug_ml": ug_ml,
                "standard_type": "MIC" if pd.isna(std_type) else str(std_type).strip(),
                "source_organism": _resolve_source_organism(assay_org, target_org),
            }
        )

    df = pd.DataFrame(cleaned_rows)
    if df.empty:
        raise ValueError("No valid records remained after unit conversion and SMILES standardization.")

    logger.info("Valid records before deduplication: %d", len(df))

    def _mode_or_first(s: pd.Series) -> str:
        m = s.mode()
        return str(m.iloc[0]) if not m.empty else str(s.iloc[0])

    # Deduplicate by standardized canonical SMILES using median concentration
    dedup = (
        df.groupby("smiles", as_index=False)
        .agg(
            mic_ug_ml=("mic_ug_ml", "median"),
            standard_type=("standard_type", _mode_or_first),
            source_organism=("source_organism", _mode_or_first),
            n_measurements=("mic_ug_ml", "count"),
        )
    )
    dedup["label"] = (dedup["mic_ug_ml"] <= ACTIVE_THRESHOLD_UG_ML).astype(int)
    dedup["activity_label"] = np.where(dedup["label"] == 1, "Active", "Inactive")
    return dedup


def report_dataset_summary(df: pd.DataFrame) -> None:
    """Print dataset size, class counts, standard_type/organism breakdowns, and low-count warnings."""
    total = len(df)
    n_active = int((df["label"] == 1).sum())
    n_inactive = int((df["label"] == 0).sum())
    active_pct = 100.0 * n_active / max(total, 1)

    print(
        f"Dataset summary -> Total: {total} | Active (<=16 ug/mL): {n_active} ({active_pct:.1f}%) "
        f"| Inactive: {n_inactive} ({100.0 - active_pct:.1f}%)"
    )

    print("\nCounts by standard_type:")
    for stype, cnt in df["standard_type"].value_counts().items():
        print(f"  {stype}: {cnt}")

    print("\nCounts by source_organism:")
    for org, cnt in df["source_organism"].value_counts().items():
        print(f"  {org}: {cnt}")

    if n_active < MIN_CLASS_WARNING_THRESHOLD:
        logger.warning(
            "Low class count: Active class has %d compounds (< %d). Model generalization may be limited.",
            n_active,
            MIN_CLASS_WARNING_THRESHOLD,
        )
    if n_inactive < MIN_CLASS_WARNING_THRESHOLD:
        logger.warning(
            "Low class count: Inactive class has %d compounds (< %d). Model generalization may be limited.",
            n_inactive,
            MIN_CLASS_WARNING_THRESHOLD,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch or curate C. albicans bioactivity data.")
    parser.add_argument("--output", type=Path, default=Path("data.csv"), help="Output CSV path.")
    parser.add_argument(
        "--from-csv",
        type=Path,
        default=None,
        help="Path to a manually exported ChEMBL bioactivity CSV (skips ChEMBL API fetch).",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Optional cap on raw ChEMBL records to fetch.",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=500,
        help="Page size for checkpointed ChEMBL API fetching.",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=DEFAULT_CACHE_PATH,
        help="JSONL checkpoint file path for ChEMBL API page caching.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore any existing ChEMBL page checkpoint cache.",
    )
    args = parser.parse_args()

    if args.from_csv is not None:
        raw_df = load_chembl_csv(args.from_csv)
    else:
        raw_df = fetch_chembl_activities(
            max_records=args.max_records,
            page_size=args.page_size,
            cache_path=args.cache_path,
            use_cache=not args.no_cache,
        )

    curated_df = curate_dataset(raw_df)
    tmp_out = args.output.with_suffix(".csv.tmp")
    curated_df.to_csv(tmp_out, index=False)
    tmp_out.replace(args.output)
    logger.info("Saved %d rows to %s", len(curated_df), args.output)
    report_dataset_summary(curated_df)


if __name__ == "__main__":
    main()
