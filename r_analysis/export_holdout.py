#!/usr/bin/env python3
"""Export *existing* DiaVigil holdout predictions for a separate R audit.

Run in the trusted original DiaVigil environment (e.g., Google Colab).
This script never fits a model, recalibrates probabilities, or changes thresholds.
Requires pandas, numpy, pyarrow, joblib; joblib loads only TRUSTED files.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

N_EXPECTED = 19875
N_POS_EXPECTED = 2240
REQUIRED_HOLDOUT = ("encounter_id", "patient_nbr", "target", "age", "gender", "race")
REQUIRED_ARTIFACT = ("y_test", "test_cal_probs", "test_preds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def make_export(holdout: pd.DataFrame, baseline: dict, revised: dict,
                strict_reference: bool = True) -> pd.DataFrame:
    missing = set(REQUIRED_HOLDOUT).difference(holdout.columns)
    if missing:
        raise ValueError(f"Missing holdout columns: {sorted(missing)}")
    if holdout[list(REQUIRED_HOLDOUT)].isna().any().any():
        raise ValueError("Missing identifiers, outcome, or demographic labels; review before export")
    if holdout["encounter_id"].duplicated().any():
        raise ValueError("encounter_id must be unique per holdout encounter")
    if holdout["patient_nbr"].isna().any():
        raise ValueError("Patient grouping identifiers are missing")

    y = holdout["target"].to_numpy()
    if not np.isin(y, [0, 1]).all():
        raise ValueError("target must be binary 0/1")
    n = len(y)
    arrays = {}
    for label, artifact in (("original", baseline), ("revised", revised)):
        absent = set(REQUIRED_ARTIFACT) - set(artifact)
        if absent:
            raise ValueError(f"{label}: missing artifact fields {sorted(absent)}")
        labels = np.asarray(artifact["y_test"])
        probs = np.asarray(artifact["test_cal_probs"], dtype=float)
        preds = np.asarray(artifact["test_preds"])
        if len(labels) != n or len(probs) != n or len(preds) != n:
            raise ValueError(f"{label}: length mismatch with holdout")
        if not np.array_equal(labels, y):
            raise ValueError(f"{label}: labels do not align with holdout order")
        if not np.isfinite(probs).all() or not ((probs >= 0) & (probs <= 1)).all():
            raise ValueError(f"{label}: probabilities must be finite and within [0,1]")
        if not np.isin(preds, [0, 1]).all():
            raise ValueError(f"{label}: predictions must be binary 0/1")
        arrays[f"{label}_prob"] = probs
        arrays[f"{label}_pred"] = preds.astype(int)

    if strict_reference:
        if n != N_EXPECTED or int(y.sum()) != N_POS_EXPECTED:
            raise ValueError("Holdout count or positive count does not match reported DiaVigil study")
        if int(arrays["original_pred"].sum()) != 2742:
            raise ValueError("Original prediction count differs from published holdout result")
        if int(arrays["revised_pred"].sum()) != 3194:
            raise ValueError("Revised prediction count differs from published holdout result")

    # Generated integer cluster codes preserve patient grouping, not patient identity.
    # Not a privacy guarantee; derived encounter-level CSV should remain unpublished.
    group_ids, _ = pd.factorize(holdout["patient_nbr"], sort=False)
    out = pd.DataFrame({
        "encounter_row": np.arange(n, dtype=int),
        "patient_group_id": group_ids.astype(int),
        "target": y.astype(int),
        "age": holdout["age"].astype(str).to_numpy(),
        "gender": holdout["gender"].astype(str).to_numpy(),
        "race": holdout["race"].astype(str).to_numpy(),
        **arrays,
    })
    assert out["patient_group_id"].nunique() == holdout["patient_nbr"].nunique()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True,
                        help="Trusted DiaVigil data/processed directory")
    parser.add_argument("--output", type=Path, default=Path("r_analysis/data/holdout_predictions.csv"))
    parser.add_argument("--force", action="store_true", help="Explicitly overwrite existing output")
    parser.add_argument("--no-strict-reference", action="store_true",
                        help="Disable checks against study-specific published totals")
    args = parser.parse_args()
    d = args.artifact_dir
    files = {
        "holdout": d / "audit_test_cohort.parquet",
        "original": d / "fairness_audit_results.joblib",
        "revised": d / "step23_holdout_evaluation.joblib",
    }
    for key, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {key} file: {path}")
    if args.output.exists() and not args.force:
        raise FileExistsError(f"Output exists (pass --force to overwrite): {args.output}")
    holdout = pd.read_parquet(files["holdout"]).reset_index(drop=True)
    # Never load joblib from untrusted sources.
    original = joblib.load(files["original"])
    revised = joblib.load(files["revised"])
    out = make_export(holdout, original, revised, strict_reference=not args.no_strict_reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    metadata = {
        "description": "Existing holdout outputs for supplementary exploratory statistical audit; NOT out-of-fold predictions",
        "encounter_count": int(len(out)),
        "positive_count": int(out["target"].sum()),
        "patient_cluster_count": int(out["patient_group_id"].nunique()),
        "original_positive_predictions": int(out["original_pred"].sum()),
        "revised_positive_predictions": int(out["revised_pred"].sum()),
        "sources_sha256": {key: sha256_file(path) for key, path in files.items()},
        "export_sha256": sha256_file(args.output),
        "warning": "Prediction arrays lack encounter IDs. Label agreement and provenance corroborate, but do not prove, row alignment where repeated labels occur. Keep CSV private.",
    }
    meta_path = args.output.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"Export: {args.output}; metadata: {meta_path}")


if __name__ == "__main__":
    main()
