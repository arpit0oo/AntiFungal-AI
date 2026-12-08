"""Train and evaluate Random Forest and XGBoost models with Bemis-Murcko scaffold split."""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from features import (
    DESCRIPTOR_NAMES,
    FEATURE_NAMES,
    MORGAN_N_BITS,
    MORGAN_RADIUS,
    featurize_mol,
    get_murcko_scaffold,
    parse_and_standardize,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def scaffold_split(
    scaffolds: list[str],
    train_frac: float = 0.8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform Bemis-Murcko scaffold split so no scaffold leaks across train/test."""
    scaffold_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, scaf in enumerate(scaffolds):
        scaffold_to_indices[scaf].append(idx)

    # Sort largest scaffold groups first (MoleculeNet convention) with deterministic tie-break
    rng = np.random.default_rng(seed)
    groups = list(scaffold_to_indices.values())
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)

    n_total = len(scaffolds)
    train_cutoff = int(round(train_frac * n_total))

    train_idx: list[int] = []
    test_idx: list[int] = []
    for group in groups:
        if len(train_idx) + len(group) <= train_cutoff or len(train_idx) == 0:
            train_idx.extend(group)
        else:
            test_idx.extend(group)

    return np.array(train_idx, dtype=int), np.array(test_idx, dtype=int)


def evaluate_model(model: Any, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
    """Compute ROC-AUC, precision, recall, F1, and confusion matrix."""
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    return {
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
    }


def train_and_evaluate(data_path: Path, model_out: Path, metrics_out: Path) -> None:
    """Load data.csv, featurize, scaffold-split, train RF & XGBoost, and save artifacts."""
    df = pd.read_csv(data_path)
    logger.info("Loaded %d rows from %s", len(df), data_path)

    features_list: list[np.ndarray] = []
    scaffolds: list[str] = []
    labels: list[int] = []

    for row in df.itertuples(index=False):
        mol = parse_and_standardize(str(row.smiles))
        if mol is None:
            continue
        features_list.append(featurize_mol(mol))
        scaffolds.append(get_murcko_scaffold(mol))
        labels.append(int(row.label))

    X = np.vstack(features_list)
    y = np.array(labels, dtype=int)
    logger.info("Featurized %d compounds with %d features.", X.shape[0], X.shape[1])

    train_idx, test_idx = scaffold_split(scaffolds, train_frac=0.8, seed=42)
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    n_pos_train = int((y_train == 1).sum())
    n_neg_train = int((y_train == 0).sum())
    scale_pos_weight = float(n_neg_train / max(n_pos_train, 1))

    logger.info(
        "Scaffold split -> Train: %d (Active: %d, Inactive: %d) | Test: %d (Active: %d, Inactive: %d)",
        len(y_train),
        n_pos_train,
        n_neg_train,
        len(y_test),
        int((y_test == 1).sum()),
        int((y_test == 0).sum()),
    )

    # 1. Random Forest with balanced class weights
    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    logger.info("Training Random Forest...")
    rf.fit(X_train, y_train)
    rf_metrics = evaluate_model(rf, X_test, y_test)
    logger.info("Random Forest metrics: %s", rf_metrics)

    # 2. XGBoost with scale_pos_weight
    xgb = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42,
    )
    logger.info("Training XGBoost...")
    xgb.fit(X_train, y_train)
    xgb_metrics = evaluate_model(xgb, X_test, y_test)
    logger.info("XGBoost metrics: %s", xgb_metrics)

    models = {
        "Random Forest": (rf, rf_metrics),
        "XGBoost": (xgb, xgb_metrics),
    }
    best_name = max(models.keys(), key=lambda k: models[k][1]["roc_auc"])
    best_model, best_metrics = models[best_name]
    logger.info("Best model: %s (ROC-AUC = %.4f)", best_name, best_metrics["roc_auc"])

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "feature_names": FEATURE_NAMES,
        "morgan_radius": MORGAN_RADIUS,
        "morgan_n_bits": MORGAN_N_BITS,
        "descriptor_names": DESCRIPTOR_NAMES,
        "threshold": 0.5,
        "feature_importances": best_model.feature_importances_.astype(float).tolist(),
    }
    joblib.dump(artifact, model_out, compress=3)
    logger.info("Saved best model bundle to %s", model_out)

    metrics_payload = {
        "dataset": {
            "total_compounds": int(len(y)),
            "active_compounds": int((y == 1).sum()),
            "inactive_compounds": int((y == 0).sum()),
            "active_rate": round(float(y.mean()), 4),
            "activity_threshold_ug_ml": 16.0,
            "train_size": int(len(y_train)),
            "test_size": int(len(y_test)),
            "unique_scaffolds": int(len(set(scaffolds))),
            "split_method": "Bemis-Murcko scaffold split (80/20)",
        },
        "best_model": best_name,
        "models": {
            "Random Forest": rf_metrics,
            "XGBoost": xgb_metrics,
        },
    }
    metrics_out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    logger.info("Saved evaluation metrics to %s", metrics_out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train C. albicans activity classifiers.")
    parser.add_argument("--data", type=Path, default=Path("data.csv"), help="Input curated CSV.")
    parser.add_argument("--model-out", type=Path, default=Path("model.joblib"), help="Output model path.")
    parser.add_argument("--metrics-out", type=Path, default=Path("metrics.json"), help="Output metrics path.")
    args = parser.parse_args()

    train_and_evaluate(args.data, args.model_out, args.metrics_out)


if __name__ == "__main__":
    main()

