#!/usr/bin/env python3
"""
Utility for Cohort Authors (`scripts/export_sanitized_checkpoints.py`):
Converts local multi-seed training outputs from `step2_local_compute_all_results.py`
(`<results-dir>/multiseed_cache/*.pt` + `multiseed_ensemble_metrics.csv`) into privacy-audited,
`weights_only=True`-compliant 5-Seed Deep Ensemble `.pt` bundles inside `checkpoints/` and
refreshes `checkpoints/CHECKPOINT_MANIFEST.json`.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from sleep_brain_age.checkpoints import inspect_checkpoint_security, sanitize_checkpoint_dict


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def refresh_manifest(ckpt_dir: Path) -> None:
    entries = []
    for pt in sorted(ckpt_dir.glob("*.pt")):
        errs = inspect_checkpoint_security(pt)
        if errs:
            raise RuntimeError(f"Refusing to register unsafe checkpoint {pt.name}: {errs}")
        obj = torch.load(pt, map_location="cpu", weights_only=True)
        entries.append({
            "filename": pt.name,
            "sha256": sha256_file(pt),
            "size_bytes": pt.stat().st_size,
            "schema_version": obj["schema_version"],
            "variant_key": obj["variant_spec"]["key"],
            "display_name": obj["variant_spec"]["display_name"],
            "protocol": obj["variant_spec"]["protocol"],
            "use_stage": obj["variant_spec"]["use_stage"],
            "use_events": obj["variant_spec"]["use_events"],
            "is_ensemble": obj["is_ensemble"],
            "seeds": obj["seeds"],
            "trainable_params": obj["trainable_params"],
            "val_bias_alpha": obj["val_bias_alpha"],
            "val_bias_beta": obj["val_bias_beta"],
            "weights_only_verified": True,
            "contains_patient_data": False,
        })
    manifest = {
        "repository": "SleepBrainAgeTransformer",
        "policy": "Zero subject-level data. Pure PyTorch weights_only=True neural parameters and aggregate 64-bin training moments.",
        "checkpoints": entries,
    }
    (ckpt_dir / "CHECKPOINT_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] Updated {ckpt_dir / 'CHECKPOINT_MANIFEST.json'} ({len(entries)} verified checkpoints).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export sanitized weights_only=True 5-seed ensemble checkpoints.")
    parser.add_argument("--results-dir", type=str, required=True, help="Local results_brain_age/ directory from Step 2.")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "checkpoints"), help="Target checkpoints/ directory.")
    parser.add_argument("--norm-scope", type=str, default="full_train", help="Normalization scope tag used in Step 2.")
    args = parser.parse_args()

    res_dir = Path(args.results_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = res_dir / "multiseed_cache"

    ens_csv = res_dir / "multiseed_ensemble_metrics.csv"
    ens_lookup = {}
    if ens_csv.exists():
        edf = pd.read_csv(ens_csv)
        ens_lookup = edf.set_index("Variant_Key").to_dict("index")

    targets = [
        ("primary_locked_trimodal", "primary_locked_trimodal_5seed_ensemble.pt"),
        ("1_pure_c4m1_wearable", "v1_pure_c4m1_wearable_5seed_ensemble.pt"),
        ("2_bimodal_spec_stage", "v2_bimodal_spec_stage_5seed_ensemble.pt"),
        ("7_full_trimodal_salience", "v7_full_trimodal_salience_5seed_ensemble.pt"),
    ]

    exported = 0
    for vkey, out_name in targets:
        seed_pts = sorted(cache_dir.glob(f"{vkey}__seed_*__norm_{args.norm_scope}.pt"))
        if not seed_pts:
            continue
        members = []
        first_obj = None
        for sp in seed_pts:
            raw = torch.load(sp, map_location="cpu", weights_only=False)
            if first_obj is None:
                first_obj = raw
            members.append({
                "seed": int(raw["seed"]),
                "model_state": raw["model_state"],
                "best_val_mae": float(raw.get("best_val_mae", float("nan"))),
            })
        members.sort(key=lambda m: m["seed"])
        row_m = ens_lookup.get(vkey, {})
        alpha = float(row_m.get("Val_Bias_Slope_alpha", -0.38))
        beta = float(row_m.get("Val_Bias_Intercept_beta", 23.0))

        raw_bundle = {
            "variant_spec": first_obj.get("variant_spec") or first_obj.get("variant_config") or {"key": vkey},
            "members": members,
            "base_age": first_obj.get("base_age", 61.433435),
            "spec_mean": first_obj["spec_mean"],
            "spec_std": first_obj["spec_std"],
        }
        clean = sanitize_checkpoint_dict(raw_bundle, val_bias_alpha=alpha, val_bias_beta=beta)
        dst = out_dir / out_name
        torch.save(clean, dst)
        errs = inspect_checkpoint_security(dst)
        if errs:
            dst.unlink(missing_ok=True)
            raise RuntimeError(f"Sanitization failed for {dst.name}: {errs}")
        exported += 1
        print(f"  [EXPORTED] {dst.name} ({len(members)} seeds: {clean['seeds']}, params={clean['trainable_params']:,})")

    refresh_manifest(out_dir)
    print(f"[DONE] Exported {exported} sanitized multi-seed ensemble checkpoint(s).")


if __name__ == "__main__":
    main()
