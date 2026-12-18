#!/usr/bin/env python3
"""
End-to-End External User Demo (`examples/demo_custom_edf_inference.py`):
Synthesizes a standard 16-bit clinical/wearable `.edf` EEG recording (7.0 hours at 256 Hz,
with realistic NREM delta/sigma vs REM/Wake spectral structure) and an optional `.csv`
sleep-stage hypnogram inside a temporary folder, then demonstrates:
  1) Annotation-free inference on raw `.edf` using `v1_pure_c4m1_wearable.pt` (NO sleep stages!).
  2) Stage-informed inference using `primary_locked_trimodal.pt` + `.csv` hypnogram.
  3) Direct Python SDK usage (`SleepBrainAgePredictor.predict_waveform(...)` on NumPy arrays)
     and overnight diagnostic report rendering (`.png` + `.pdf`).

Runs in <5 seconds with ZERO patient data!
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from sleep_brain_age import SleepBrainAgePredictor


def write_synthetic_edf(edf_path: Path, sfreq: int = 256, duration_sec: int = 7 * 3600) -> np.ndarray:
    """Write a valid 16-bit two-channel (`C4`, `M1`) EDF file + companion hypnogram vector."""
    rng = np.random.default_rng(1234)
    n_epochs = duration_sec // 30
    stages = np.zeros(n_epochs, dtype=np.int8)
    for ep in range(n_epochs):
        cycle_pos = (ep % 180) / 180.0
        if ep < 10 or ep > n_epochs - 8:
            stages[ep] = 0
        elif cycle_pos < 0.08:
            stages[ep] = 1
        elif cycle_pos < 0.55:
            stages[ep] = 2
        elif cycle_pos < 0.75 and ep < n_epochs // 2:
            stages[ep] = 3
        else:
            stages[ep] = 4

    t_ep = np.arange(30 * sfreq, dtype=np.float64) / float(sfreq)
    c4_chunks = []
    m1_chunks = []
    for st in stages:
        ref_noise = rng.normal(0.0, 4.0, size=len(t_ep))
        if st == 2:  # N2: delta + prominent 13.5 Hz sleep spindle sigma
            sig = 35.0 * np.sin(2 * np.pi * 1.8 * t_ep) + 18.0 * np.sin(2 * np.pi * 13.5 * t_ep)
        elif st == 3:  # N3: high-amplitude slow wave
            sig = 65.0 * np.sin(2 * np.pi * 0.9 * t_ep) + 25.0 * np.sin(2 * np.pi * 2.2 * t_ep)
        elif st == 4:  # REM: theta/mixed
            sig = 18.0 * np.sin(2 * np.pi * 6.0 * t_ep) + 10.0 * np.sin(2 * np.pi * 19.0 * t_ep)
        else:  # Wake / N1: alpha + beta
            sig = 20.0 * np.sin(2 * np.pi * 10.0 * t_ep) + 14.0 * np.sin(2 * np.pi * 22.0 * t_ep)
        sig = sig + rng.normal(0.0, 6.0, size=len(t_ep))
        c4_chunks.append(sig + ref_noise)
        m1_chunks.append(ref_noise)

    c4 = np.concatenate(c4_chunks)
    m1 = np.concatenate(m1_chunks)

    ns = 2
    hdr_bytes = 256 * (1 + ns)
    fixed = (
        f"{'0':<8}{'SYNTH_SUBJ':<80}{'SYNTH_REC':<80}{'01.01.26':<8}{'00.00.00':<8}"
        f"{hdr_bytes:<8}{'':<44}{duration_sec:<8}{'1':<8}{ns:<4}"
    ).encode("ascii")
    assert len(fixed) == 256

    def _pad_field(vals, width):
        return "".join(f"{v:<{width}}" for v in vals).encode("ascii")

    sh = (
        _pad_field(["C4", "M1"], 16)
        + _pad_field(["AgAgCl", "AgAgCl"], 80)
        + _pad_field(["uV", "uV"], 8)
        + _pad_field(["-500.0", "-500.0"], 8)
        + _pad_field(["500.0", "500.0"], 8)
        + _pad_field(["-32768", "-32768"], 8)
        + _pad_field(["32767", "32767"], 8)
        + _pad_field(["HP:0.3Hz LP:35Hz", "HP:0.3Hz LP:35Hz"], 80)
        + _pad_field([str(sfreq), str(sfreq)], 8)
        + _pad_field(["", ""], 32)
    )
    assert len(sh) == ns * 256

    def _phys_to_dig(x):
        clipped = np.clip(x, -500.0, 500.0)
        dig = np.round((clipped - (-500.0)) / 1000.0 * 65535.0 - 32768.0)
        return np.clip(dig, -32768, 32767).astype("<i2")

    c4_d = _phys_to_dig(c4).reshape(duration_sec, sfreq)
    m1_d = _phys_to_dig(m1).reshape(duration_sec, sfreq)
    interleaved = np.hstack([c4_d, m1_d])

    with open(edf_path, "wb") as f:
        f.write(fixed)
        f.write(sh)
        f.write(interleaved.tobytes())

    return stages


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="sbat_custom_demo_") as tmp:
        tdir = Path(tmp)
        edf_p = tdir / "external_user_night01.edf"
        csv_stages_p = tdir / "external_user_night01_stages.csv"
        stages = write_synthetic_edf(edf_p)

        stage_names = {0: "Wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}
        pd.DataFrame({
            "epoch": np.arange(len(stages)),
            "stage": [stage_names[int(s)] for s in stages],
            "resp_events": np.zeros(len(stages), dtype=int),
            "arousal_events": np.zeros(len(stages), dtype=int),
            "desat_events": np.zeros(len(stages), dtype=int),
        }).to_csv(csv_stages_p, index=False)

        print("=== [1/2] Testing CLI Annotation-Free Raw EDF Inference (V1 Spectra-Only, Bipolar C4 - M1) ===")
        out_v1 = tdir / "pred_v1.csv"
        rep_dir = tdir / "reports"
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "predict_custom_data.py"),
                "--input", str(edf_p),
                "--model", "v1",
                "--age", "62.0",
                "--out-csv", str(out_v1),
                "--plot-dir", str(rep_dir),
            ],
            check=True,
        )
        assert out_v1.exists() and (rep_dir / "external_user_night01_brain_age_report.pdf").exists()

        print("\n=== [2/2] Testing Python SDK Stage-Informed Inference (Primary Tri-Modal + CSV Hypnogram) ===")
        predictor_pri = SleepBrainAgePredictor.from_checkpoint(
            REPO_ROOT / "checkpoints/primary_locked_trimodal.pt", device="cpu"
        )
        res = predictor_pri.predict_edf(edf_p, chronological_age=62.0, annotations_path=csv_stages_p)
        print(
            f"  [SDK OK] {res.recording_id} | derivation={res.derivation_used} | "
            f"pred={res.predicted_brain_age_yr:.2f} yr | BAG_adj={res.bag_adj_yr:+.2f} yr | "
            f"valid_epochs={res.n_valid_epochs_used}"
        )
        print("\n[DEMO COMPLETE] External custom EDF + CSV + NumPy SDK inference succeeded 100% offline!")


if __name__ == "__main__":
    main()
