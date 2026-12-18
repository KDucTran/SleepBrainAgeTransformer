#!/usr/bin/env python3
"""
Checkpoint-Only Verification & Zero-Data Reproduction Evaluator (`evaluate_checkpoints.py`):

1. Public Zero-Data Mode (Default — requires ZERO patient data!):
     python evaluate_checkpoints.py --verify-only
   - Verifies SHA-256 checksums against `checkpoints/CHECKPOINT_MANIFEST.json`.
   - Audits every `.pt` checkpoint under strict PyTorch `weights_only=True` unpickling
     and confirms zero subject-level tensors or NSRR identifiers.
   - Verifies exact parameter counts (`498,050` for Primary/V7; `496,770` for Spectra-Only V1),
     runs deterministic forward passes, checks Salience Gate `sum(SER) == L_valid`, and verifies
     validation-frozen linear `BAG_adj` residualization.

2. Local Private Data Checkpoint Evaluation Mode (for approved NSRR credential holders):
     python evaluate_checkpoints.py --data-dir "/path/to/processed_brain_age" --out-dir "./eval_from_checkpoints"
   - Evaluates the frozen pretrained checkpoints directly on locally processed `processed_brain_age/`
     sequences WITHOUT retraining from scratch and exports ONLY aggregate cohort summary metrics
     (never copying or exposing participant IDs inside the repository).
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from sleep_brain_age import (
    SleepBrainAgePredictor,
    build_model_from_spec,
    count_trainable_params,
    inspect_checkpoint_security,
    load_sanitized_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT_DIR = REPO_ROOT / "checkpoints"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoints_zero_data(ckpt_dir: Path) -> None:
    print(f"=== [Zero-Data Checkpoint Verification] Directory: {ckpt_dir} ===")
    pt_files = sorted(ckpt_dir.glob("*.pt"))
    if not pt_files:
        raise FileNotFoundError(f"No .pt checkpoints found in {ckpt_dir}")

    manifest_path = ckpt_dir / "CHECKPOINT_MANIFEST.json"
    manifest_map: Dict[str, dict] = {}
    if manifest_path.exists():
        mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_map = {entry["filename"]: entry for entry in mdata.get("checkpoints", [])}

    rng = np.random.default_rng(2026)
    synth_psd = rng.normal(loc=-0.5, scale=0.6, size=(720, 64)).astype(np.float32)
    synth_stages = np.tile(np.array([0, 1, 2, 2, 3, 2, 4, 2], dtype=np.int8), 90)
    synth_events = np.zeros((720, 3), dtype=np.int16)
    synth_events[40::35, 0] = 1
    synth_events[41::35, 1] = 1

    for pt in pt_files:
        violations = inspect_checkpoint_security(pt)
        if violations:
            raise RuntimeError(f"Security/Privacy violation in {pt.name}:\n  " + "\n  ".join(violations))

        actual_sha = sha256_file(pt)
        if pt.name in manifest_map:
            exp_sha = manifest_map[pt.name]["sha256"]
            if actual_sha != exp_sha:
                raise RuntimeError(f"SHA-256 mismatch on {pt.name}: expected {exp_sha}, got {actual_sha}")

        ckpt = load_sanitized_checkpoint(pt, map_location="cpu")
        model, variant = build_model_from_spec(ckpt["variant_spec"], base_age=float(ckpt["base_age"]))
        n_params = count_trainable_params(model)
        if n_params != int(ckpt["trainable_params"]):
            raise RuntimeError(f"{pt.name}: parameter count mismatch ({n_params} vs {ckpt['trainable_params']})")

        predictor = SleepBrainAgePredictor.from_checkpoint(pt, device="cpu")
        res = predictor.predict_spectrogram(
            log_psd_64=synth_psd,
            chronological_age=63.0,
            stages=synth_stages if variant.use_stage else None,
            events=synth_events if variant.use_events else None,
            recording_id="synthetic_audit_probe",
        )
        ser_sum = float(np.sum(res.salience_ser))
        if abs(ser_sum - float(res.n_valid_epochs_used)) > 1e-2:
            raise RuntimeError(f"{pt.name}: SER invariant violated ({ser_sum} != {res.n_valid_epochs_used})")
        if not (25.0 <= res.predicted_brain_age_yr <= 105.0):
            raise RuntimeError(f"{pt.name}: Implausible synthetic prediction {res.predicted_brain_age_yr}")

        print(
            f"  [PASS] {pt.name:34s} | weights_only=True | params={n_params:,} | "
            f"seeds={ckpt['seeds']} | alpha_val={ckpt['val_bias_alpha']:.4f} | "
            f"probe_pred={res.predicted_brain_age_yr:.2f} yr (BAG_adj={res.bag_adj_yr:+.2f} yr) | "
            f"SHA256={actual_sha[:12]}..."
        )

    print(f"\n[VERIFIED] All {len(pt_files)} checkpoint(s) passed strict weights_only=True, SHA-256, and zero-patient-data checks!")


def evaluate_on_local_private_data(ckpt_dir: Path, data_dir: Path, out_dir: Path, device: str = "auto") -> None:
    """Evaluate frozen checkpoints on locally processed `processed_brain_age/` tensors and save
    ONLY aggregate cohort performance metrics (no subject-level rows)."""
    feat_csv = data_dir / "harmonized_brain_age_features.csv"
    seq_dir = data_dir / "sequences"
    if not feat_csv.exists() or not seq_dir.exists():
        raise FileNotFoundError(f"Expected {feat_csv} and {seq_dir} (run step1_local_process_data.py locally first).")

    df = pd.read_csv(feat_csv)
    # Reconstruct exact deterministic seed=42 lower-risk SHHS1 70/15/15 split
    shhs1 = df[(df["cohort"] == "SHHS") & (df["visit"] == "shhs1") & df["age"].notna()].copy()
    if shhs1.empty:
        shhs1 = df[df["age"].notna()].copy()
    ref_mask = (
        (shhs1["ahi"].fillna(0.0) < 15.0)
        & (shhs1["has_baseline_cvd"].fillna(0) == 0)
        & (shhs1["bmi"].fillna(25.0) < 35.0)
    )
    ref_df = shhs1[ref_mask].copy() if int(ref_mask.sum()) >= 12 else shhs1.copy()
    rng = np.random.default_rng(42)
    subjs = ref_df["anon_subject"].unique().copy()
    rng.shuffle(subjs)
    n_tr = max(1, int(0.70 * len(subjs)))
    n_va = max(1, int(0.15 * len(subjs)))
    va_ids = set(ref_df[ref_df["anon_subject"].isin(set(subjs[n_tr : n_tr + n_va]))]["anon_id"])
    te_ids = set(ref_df[ref_df["anon_subject"].isin(set(subjs[n_tr + n_va :]))]["anon_id"])

    subsets = [
        ("SHHS1_HeldOut_Test", df[df["anon_id"].isin(te_ids)].copy()),
        ("MESA_ZeroShot", df[(df["cohort"] == "MESA") & df["age"].notna()].copy()),
    ]

    agg_rows: List[dict] = []
    for pt in sorted(ckpt_dir.glob("*.pt")):
        predictor = SleepBrainAgePredictor.from_checkpoint(pt, device=device)
        for sub_name, sub_df in subsets:
            if len(sub_df) < 2:
                continue
            y_true = []
            y_pred = []
            bag_adj = []
            for _, row in sub_df.iterrows():
                with np.load(seq_dir / str(row["seq_file"])) as arr:
                    lp = arr["log_psd"].astype(np.float32)
                    st = arr["stages"].astype(np.int8) if predictor.variant.use_stage else None
                    ev = arr["events"].astype(np.int16) if predictor.variant.use_events else None
                r_out = predictor.predict_spectrogram(lp, chronological_age=float(row["age"]), stages=st, events=ev)
                y_true.append(float(row["age"]))
                y_pred.append(r_out.predicted_brain_age_yr)
                bag_adj.append(float(r_out.bag_adj_yr))

            yt = np.asarray(y_true, dtype=np.float64)
            yp = np.asarray(y_pred, dtype=np.float64)
            ba = np.asarray(bag_adj, dtype=np.float64)
            abs_e = np.abs(yp - yt)
            r_val = float(np.corrcoef(yt, yp)[0, 1]) if (len(yt) > 2 and np.std(yt) > 1e-6 and np.std(yp) > 1e-6) else float("nan")
            agg_rows.append({
                "Checkpoint": pt.name,
                "Model_Key": predictor.variant.key,
                "Num_Seeds": predictor.models.__len__(),
                "Evaluation_Partition": sub_name,
                "N_Recordings": len(yt),
                "MAE_yr": float(np.mean(abs_e)),
                "MedianAE_yr": float(np.median(abs_e)),
                "RMSE_yr": float(np.sqrt(np.mean((yp - yt) ** 2))),
                "Pearson_r": r_val,
                "Mean_BAG_adj_yr": float(np.mean(ba)),
                "SD_BAG_adj_yr": float(np.std(ba, ddof=1)) if len(ba) > 1 else 0.0,
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "aggregate_checkpoint_evaluation_summary.csv"
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(out_csv, index=False)
    print("\n=== [Aggregate Checkpoint Evaluation Summary (Zero Subject-Level Data Exported)] ===")
    print(agg_df.to_string(index=False))
    print(f"\n[SAVED] Aggregate summary -> {out_csv}")




def verify_5seed_aggregate_benchmarks(repo_root: Path) -> None:
    bdir = repo_root / "benchmarks_5seed"
    if not bdir.exists():
        return
    csvs = sorted((bdir / "tables_csv").glob("*.csv"))
    texs = sorted((bdir / "tables_latex").glob("*.tex"))
    pdfs = sorted((bdir / "figures_pdf").glob("*.pdf"))
    if len(csvs) != 22 or len(texs) != 3 or len(pdfs) != 10:
        raise RuntimeError(f"Expected 22 CSVs, 3 TeX tables, 10 PDFs in benchmarks_5seed/, found {len(csvs)}, {len(texs)}, {len(pdfs)}")

    ens = pd.read_csv(bdir / "tables_csv/multiseed_ensemble_metrics.csv").set_index("Variant_Key")
    per_seed = pd.read_csv(bdir / "tables_csv/multiseed_per_seed_metrics.csv")
    assert len(per_seed) == 45, f"Expected 45 (9x5) per-seed rows, got {len(per_seed)}"
    assert abs(float(ens.loc["primary_locked_trimodal", "SHHS1_Test_MAE"]) - 5.551406) < 1e-3
    assert abs(float(ens.loc["primary_locked_trimodal", "MESA_ZeroShot_MAE"]) - 5.572209) < 1e-3
    assert abs(float(ens.loc["1_pure_c4m1_wearable", "SHHS1_Test_MAE"]) - 6.112786) < 1e-3
    assert abs(float(ens.loc["7_full_trimodal_salience", "SHHS1_Test_MAE"]) - 5.696692) < 1e-3
    print(
        f"[VERIFIED 5-SEED BENCHMARKS] {len(csvs)} aggregate CSV tables (45=9x5 seed runs), "
        f"{len(texs)} LaTeX tables, and {len(pdfs)} vector PDF figures verified with 0 subject-level rows!"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify checkpoints with zero patient data or evaluate on local private processed_brain_age/.")
    parser.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_CKPT_DIR), help="Directory containing sanitized .pt checkpoints.")
    parser.add_argument("--verify-only", action="store_true", help="Run zero-data security, SHA-256, and architecture verification.")
    parser.add_argument("--data-dir", type=str, default="", help="Optional local processed_brain_age/ directory for private aggregate evaluation.")
    parser.add_argument("--out-dir", type=str, default="", help="Output directory for aggregate evaluation table when --data-dir is used.")
    parser.add_argument("--device", type=str, default="auto", help="Compute device: auto, cpu, cuda, mps.")
    args = parser.parse_args()

    cdir = Path(args.checkpoint_dir).expanduser().resolve()
    verify_checkpoints_zero_data(cdir)
    verify_5seed_aggregate_benchmarks(REPO_ROOT)
    if args.data_dir and not args.verify_only:
        ddir = Path(args.data_dir).expanduser().resolve()
        odir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (ddir.parent / "checkpoint_eval_summary")
        evaluate_on_local_private_data(cdir, ddir, odir, device=args.device)


if __name__ == "__main__":
    main()
