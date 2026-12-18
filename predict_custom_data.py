#!/usr/bin/env python3
"""
Turnkey CLI for External Users (`predict_custom_data.py`):
Run pretrained `SleepBrainAgeTransformer` models on YOUR OWN single-channel EEG / PSG `.edf`
recordings (clinical polysomnography or home wearable EEG headbands) completely offline!

Examples:
  1) Annotation-free inference on a raw `.edf` or folder of `.edf` files (NO sleep staging required):
       python predict_custom_data.py --input /path/to/my_edfs/ --out-csv predictions.csv --plot-dir reports/

  2) Single `.edf` with digital bipolar subtraction (`C4 - M1`) and known chronological age:
       python predict_custom_data.py --input subj01.edf --channel-pos C4 --channel-ref M1 --age 63.0 --out-csv subj01.csv

  3) Stage-informed inference with a `.csv`/`.tsv`/`.txt` or NSRR/Compumedics `.xml` hypnogram:
       python predict_custom_data.py --input subj01.edf --annotations subj01_stages.csv --model primary --age 63.0

  4) Batch manifest CSV (`edf_path` column + optional `age`, `annotations_path`, `recording_id` columns):
       python predict_custom_data.py --manifest my_cohort_manifest.csv --model auto --out-csv cohort_brain_age.csv
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

from sleep_brain_age import SleepBrainAgePredictor, inspect_edf_channels

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT_DIR = REPO_ROOT / "checkpoints"

MODEL_ALIASES = {
    "v1": "v1_pure_c4m1_wearable.pt",
    "spectra_only": "v1_pure_c4m1_wearable.pt",
    "wearable": "v1_pure_c4m1_wearable.pt",
    "primary": "primary_locked_trimodal.pt",
    "v7": "v7_full_trimodal_salience.pt",
}


def resolve_checkpoint_paths(model_choice: str, ckpt_arg: Optional[List[str]], has_annotations: bool) -> List[Path]:
    if ckpt_arg:
        out: List[Path] = []
        for item in ckpt_arg:
            p = Path(item).expanduser().resolve()
            if p.is_dir():
                out.extend(sorted(p.glob("*.pt")))
            else:
                out.append(p)
        if not out:
            raise FileNotFoundError(f"No .pt checkpoint files found in {ckpt_arg}")
        return out

    key = model_choice.lower().strip()
    if key == "auto":
        fname = "primary_locked_trimodal.pt" if has_annotations else "v1_pure_c4m1_wearable.pt"
    elif key in MODEL_ALIASES:
        fname = MODEL_ALIASES[key]
    else:
        raise ValueError(f"Unknown --model '{model_choice}'. Choose from: auto, v1, primary, v7, or pass --checkpoint.")

    # Prefer a 5-seed ensemble bundle if the author placed one in checkpoints/, else single-seed sanitized checkpoint
    ens_candidate = DEFAULT_CKPT_DIR / fname.replace(".pt", "_5seed_ensemble.pt")
    if ens_candidate.exists():
        return [ens_candidate]
    p = DEFAULT_CKPT_DIR / fname
    if not p.exists():
        raise FileNotFoundError(f"Default checkpoint missing: {p}")
    return [p]


def find_companion_annotation(edf_path: Path) -> Optional[Path]:
    for suf in ("-nsrr.xml", ".xml", "_stages.csv", ".stages.csv", "_hypnogram.csv", ".tsv", ".txt"):
        cand = edf_path.with_name(edf_path.stem + suf)
        if cand.exists():
            return cand
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SleepBrainAgeTransformer on your own EDF recordings (annotation-free V1 or stage-informed Primary/V7)."
    )
    parser.add_argument("--input", type=str, default="", help="Path to a single .edf file or a directory of .edf files.")
    parser.add_argument("--manifest", type=str, default="", help="Optional CSV with columns: edf_path [, age, annotations_path].")
    parser.add_argument("--inspect-channels", action="store_true", help="Print EDF channel names, units & sampling rates and exit.")
    parser.add_argument("--annotations", type=str, default="", help="Optional sleep stage/event file (.xml, .csv, .tsv, .txt) for single-EDF input.")
    parser.add_argument("--age", type=float, default=None, help="Optional chronological age (years) for computing BAG_raw and BAG_adj.")
    parser.add_argument("--model", type=str, default="auto", help="Model variant: 'auto' (default), 'v1' (spectra-only), 'primary', or 'v7'.")
    parser.add_argument("--checkpoint", type=str, nargs="*", default=None, help="Optional custom .pt checkpoint file(s) or directory.")
    parser.add_argument("--channel", type=str, default=None, help="Explicit single EDF channel label (e.g. 'C4-M1' or 'EEG').")
    parser.add_argument("--channel-pos", type=str, default=None, help="Active electrode for digital bipolar subtraction (e.g. 'C4').")
    parser.add_argument("--channel-ref", type=str, default=None, help="Reference electrode for digital bipolar subtraction (e.g. 'M1').")
    parser.add_argument("--auto-trim-wake", action="store_true", help="Apply spectral delta/beta edge-wake trimming on un-staged raw EDFs.")
    parser.add_argument("--out-csv", type=str, default="custom_brain_age_predictions.csv", help="Output CSV path for summary predictions.")
    parser.add_argument("--save-epoch-ser-dir", type=str, default="", help="Optional directory to export per-30s-epoch Salience SER CSVs.")
    parser.add_argument("--plot-dir", type=str, default="", help="Optional directory to save overnight spectrogram + SER diagnostic figures (.png & .pdf).")
    parser.add_argument("--device", type=str, default="auto", help="Compute device: 'auto', 'cpu', 'cuda', or 'mps'.")
    args = parser.parse_args()

    if not args.input and not args.manifest:
        parser.error("Provide either --input <file.edf | folder/> or --manifest <cohort.csv>.")

    if args.inspect_channels:
        p = Path(args.input).expanduser().resolve()
        edf_list = [p] if p.is_file() else sorted(p.glob("*.edf"))
        for ep in edf_list[:10]:
            print(f"=== {ep.name} ===")
            for ch in inspect_edf_channels(ep):
                print(
                    f"  [{ch['index']:2d}] {ch['label']:16s} | unit={str(ch['unit']):6s} | "
                    f"fs={ch['sampling_rate_hz']:6.1f} Hz | duration={ch['duration_sec']/3600.0:.2f} h"
                )
        return

    jobs = []
    if args.manifest:
        mdf = pd.read_csv(Path(args.manifest).expanduser().resolve())
        if "edf_path" not in mdf.columns:
            raise ValueError("--manifest CSV must include an 'edf_path' column.")
        for _, r in mdf.iterrows():
            ep = Path(str(r["edf_path"])).expanduser().resolve()
            ann_val = r.get("annotations_path", "")
            ann_p = Path(str(ann_val)).expanduser().resolve() if pd.notna(ann_val) and str(ann_val).strip() else find_companion_annotation(ep)
            age_v = float(r["age"]) if ("age" in mdf.columns and pd.notna(r["age"])) else args.age
            jobs.append((ep, ann_p, age_v))
    else:
        in_p = Path(args.input).expanduser().resolve()
        if in_p.is_file():
            ann_p = Path(args.annotations).expanduser().resolve() if args.annotations else find_companion_annotation(in_p)
            jobs.append((in_p, ann_p, args.age))
        elif in_p.is_dir():
            edfs = sorted([f for f in in_p.iterdir() if f.is_file() and f.suffix.lower() == ".edf" and not f.name.startswith(".")])
            if not edfs:
                raise FileNotFoundError(f"No .edf files found in {in_p}")
            for ep in edfs:
                jobs.append((ep, find_companion_annotation(ep), args.age))
        else:
            raise FileNotFoundError(f"Input path not found: {in_p}")

    # Cache loaded predictors by resolved checkpoint signature
    predictors = {}
    rows = []
    ser_dir = Path(args.save_epoch_ser_dir).expanduser().resolve() if args.save_epoch_ser_dir else None
    plot_dir = Path(args.plot_dir).expanduser().resolve() if args.plot_dir else None
    if ser_dir:
        ser_dir.mkdir(parents=True, exist_ok=True)
    if plot_dir:
        plot_dir.mkdir(parents=True, exist_ok=True)

    for idx, (edf_p, ann_p, age_val) in enumerate(jobs, start=1):
        use_ann = ann_p if (args.model.lower() != "v1") else None
        ckpt_paths = resolve_checkpoint_paths(args.model, args.checkpoint, has_annotations=(use_ann is not None))
        sig = tuple(str(x) for x in ckpt_paths)
        if sig not in predictors:
            predictors[sig] = SleepBrainAgePredictor.from_checkpoint(ckpt_paths, device=args.device)
        pred_engine = predictors[sig]

        res = pred_engine.predict_edf(
            edf_path=edf_p,
            chronological_age=age_val,
            channel=args.channel,
            channel_pos=args.channel_pos,
            channel_ref=args.channel_ref,
            annotations_path=use_ann,
            auto_spectral_trim_when_unstaged=args.auto_trim_wake,
        )
        summary = res.to_summary_dict()
        rows.append(summary)

        bag_msg = f" | BAG_adj={res.bag_adj_yr:+.2f} yr" if res.bag_adj_yr is not None else ""
        print(
            f"[{idx}/{len(jobs)}] {res.recording_id} ({res.derivation_used}, {res.active_duration_hours:.2f} h, "
            f"model={res.model_key}, seeds={res.num_ensemble_members}) -> "
            f"Pred Brain Age = {res.predicted_brain_age_yr:.2f} yr{bag_msg}"
        )

        if ser_dir:
            ep_df = pd.DataFrame({
                "epoch_30s": range(res.n_valid_epochs_used),
                "hour_from_window_start": [e * 30.0 / 3600.0 for e in range(res.n_valid_epochs_used)],
                "sleep_stage_code": res.stages_window,
                "salience_weight": res.salience_weights,
                "salience_SER": res.salience_ser,
            })
            ep_df.to_csv(ser_dir / f"{res.recording_id}_epoch_salience_SER.csv", index=False)

        if plot_dir:
            pred_engine.plot_night_report(res, plot_dir / f"{res.recording_id}_brain_age_report.png")
            pred_engine.plot_night_report(res, plot_dir / f"{res.recording_id}_brain_age_report.pdf")

    out_csv = Path(args.out_csv).expanduser().resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n[SAVED] Summary predictions ({len(rows)} recordings) -> {out_csv}")


if __name__ == "__main__":
    main()
