#!/usr/bin/env python3
"""End-to-end synthetic verification test for the 3-file local SleepBrainAgeTransformer suite.
Generates 100% synthetic EDF waveforms, NSRR-formatted XML hypnograms, and synthetic clinical
CSV tables in an isolated temporary folder, then executes:
  1) step1_local_process_data.py
  2) step2_local_compute_all_results.py (--epochs 2 --ablation-mode full)
  3) step3_local_plot_figures.py
Asserts that all anonymized tables, sensitivity audits, and 9 publication PDF/PNG figures succeed."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def _pad_ascii(val: str, width: int) -> bytes:
    s = str(val)[:width]
    return s.ljust(width, " ").encode("ascii")


def write_synthetic_edf(edf_path: Path, channels: list, sfreq: int, duration_sec: int, rng: np.random.Generator, unit: str = "uV") -> None:
    """Write a minimal valid 16-bit EDF waveform with synthetic multi-band sleep oscillations."""
    edf_path.parent.mkdir(parents=True, exist_ok=True)
    ns = len(channels)
    hdr_bytes = 256 * (1 + ns)
    t = np.arange(duration_sec * sfreq, dtype=np.float64) / sfreq
    sigs = []
    scale = 0.001 if unit == "mV" else 1.0
    for idx in range(ns):
        wave = (
            35.0 * np.sin(2.0 * np.pi * 1.2 * t + idx)
            + 14.0 * np.sin(2.0 * np.pi * 13.0 * t)
            + rng.normal(0.0, 8.0, size=len(t))
        ) * scale
        sigs.append(wave.reshape(duration_sec, sfreq))

    pmin_v, pmax_v = (-0.5, 0.5) if unit == "mV" else (-500.0, 500.0)
    dmin_v, dmax_v = -32768, 32767

    fixed = (
        _pad_ascii("0", 8)
        + _pad_ascii("SYNTH_SUBJECT", 80)
        + _pad_ascii("SYNTH_REC", 80)
        + _pad_ascii("01.01.00", 8)
        + _pad_ascii("00.00.00", 8)
        + _pad_ascii(str(hdr_bytes), 8)
        + _pad_ascii("", 44)
        + _pad_ascii(str(duration_sec), 8)
        + _pad_ascii("1", 8)
        + _pad_ascii(str(ns), 4)
    )
    assert len(fixed) == 256

    sh = (
        b"".join(_pad_ascii(ch, 16) for ch in channels)
        + b"".join(_pad_ascii("AgAgCl", 80) for _ in channels)
        + b"".join(_pad_ascii(unit, 8) for _ in channels)
        + b"".join(_pad_ascii(f"{pmin_v:.1f}", 8) for _ in channels)
        + b"".join(_pad_ascii(f"{pmax_v:.1f}", 8) for _ in channels)
        + b"".join(_pad_ascii(str(dmin_v), 8) for _ in channels)
        + b"".join(_pad_ascii(str(dmax_v), 8) for _ in channels)
        + b"".join(_pad_ascii("HP:0.3Hz LP:35Hz", 80) for _ in channels)
        + b"".join(_pad_ascii(str(sfreq), 8) for _ in channels)
        + b"".join(_pad_ascii("", 32) for _ in channels)
    )
    assert len(sh) == 256 * ns

    rec_chunks = []
    for sec in range(duration_sec):
        for idx in range(ns):
            phys = np.clip(sigs[idx][sec], pmin_v, pmax_v)
            dig = np.round((phys - pmin_v) / (pmax_v - pmin_v) * (dmax_v - dmin_v) + dmin_v).astype("<i2")
            rec_chunks.append(dig.tobytes())

    with open(edf_path, "wb") as f:
        f.write(fixed)
        f.write(sh)
        for ch_bytes in rec_chunks:
            f.write(ch_bytes)


def write_synthetic_xml(xml_path: Path, n_epochs: int) -> None:
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    cycle = ["Wake|0", "Stage 1 sleep|1", "Stage 2 sleep|2", "Stage 3 sleep|3", "REM sleep|5"]
    items = ['<?xml version="1.0" encoding="UTF-8"?><PSGAnnotation><ScoredEvents>']
    for ep in range(n_epochs):
        st = "Wake|0" if (ep < 4 or ep >= n_epochs - 4) else cycle[(ep // 6) % len(cycle)]
        items.append(
            f"<ScoredEvent><EventType>Stages|Stages</EventType><EventConcept>{st}</EventConcept>"
            f"<Start>{ep * 30.0:.1f}</Start><Duration>30.0</Duration></ScoredEvent>"
        )
        if ep % 11 == 5:
            items.append(
                f"<ScoredEvent><EventType>Respiratory</EventType><EventConcept>Hypopnea</EventConcept>"
                f"<Start>{ep * 30.0 + 5.0:.1f}</Start><Duration>12.0</Duration></ScoredEvent>"
            )
    items.append("</ScoredEvents></PSGAnnotation>")
    xml_path.write_text("".join(items), encoding="utf-8")


def build_synthetic_tree(root: Path) -> None:
    rng = np.random.default_rng(42)
    dur_sec = 45 * 30  # 45 epochs (22.5 minutes)

    # 1. SHHS synthetic (30 shhs1 + 12 shhs2)
    shhs_harm, shhs_cvd = [], []
    for i in range(1, 37):
        sid = 9000 + i
        age1 = float(rng.integers(42, 86))
        ahi1 = float(rng.uniform(1.0, 12.0)) if i <= 20 else float(rng.uniform(18.0, 48.0))
        bmi1 = float(rng.uniform(22.0, 31.0))
        sex = "female" if i % 2 == 0 else "male"
        write_synthetic_edf(root / "SHHS Dataset" / "edfs" / "shhs1" / f"synth-shhs1-{sid}.edf", ["EEG"], 125, dur_sec, rng, "uV")
        write_synthetic_xml(root / "SHHS Dataset" / "annotations-events-nsrr" / "shhs1" / f"synth-shhs1-{sid}-nsrr.xml", 45)
        shhs_harm.append({"nsrrid": sid, "visitnumber": 1, "nsrr_age": age1, "nsrr_sex": sex, "nsrr_race": "white", "nsrr_bmi": bmi1, "nsrr_ahi_hp3u": ahi1})
        shhs_cvd.append({
            "nsrrid": sid, "prev_mi": 0, "prev_stk": 0, "prev_chf": 0,
            "vital": 0 if (i > 16 and i % 2 == 0) else 1,
            "censdate": int(rng.integers(900, 4500)),
        })
        if i <= 12:
            write_synthetic_edf(root / "SHHS Dataset" / "edfs" / "shhs2" / f"synth-shhs2-{sid}.edf", ["EEG"], 128, dur_sec, rng, "uV")
            write_synthetic_xml(root / "SHHS Dataset" / "annotations-events-nsrr" / "shhs2" / f"synth-shhs2-{sid}-nsrr.xml", 45)
            shhs_harm.append({"nsrrid": sid, "visitnumber": 2, "nsrr_age": age1 + 5.2, "nsrr_sex": sex, "nsrr_race": "white", "nsrr_bmi": bmi1 + 0.3, "nsrr_ahi_hp3u": ahi1 + 1.5})

    (root / "SHHS Dataset" / "datasets").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(shhs_harm).to_csv(root / "SHHS Dataset" / "datasets" / "shhs-harmonized-dataset-synthetic.csv", index=False)
    pd.DataFrame(shhs_cvd).to_csv(root / "SHHS Dataset" / "datasets" / "shhs-cvd-summary-dataset-synthetic.csv", index=False)

    # 2. MESA synthetic (12 recordings across 4 groups, 256 Hz mV)
    mesa_harm = []
    races = ["white", "black", "hispanic", "chinese"]
    for i in range(1, 13):
        mid = 100 + i
        write_synthetic_edf(root / "mesa" / "polysomnography" / "edfs" / f"mesa-sleep-{mid:04d}.edf", ["EEG3"], 256, dur_sec, rng, "mV")
        write_synthetic_xml(root / "mesa" / "polysomnography" / "annotations-events-nsrr" / f"mesa-sleep-{mid:04d}-nsrr.xml", 45)
        mesa_harm.append({
            "nsrrid": mid, "nsrr_age": float(rng.integers(56, 85)),
            "nsrr_sex": "female" if i % 2 == 0 else "male",
            "nsrr_race": races[i % 4],
            "nsrr_bmi": float(rng.uniform(23.0, 33.0)),
            "nsrr_ahi_hp3u": float(rng.uniform(3.0, 35.0)),
        })
    (root / "mesa" / "datasets").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(mesa_harm).to_csv(root / "mesa" / "datasets" / "mesa-sleep-harmonized-dataset-synthetic.csv", index=False)

    # 3. ABC synthetic (8 paired subjects, 256 Hz common-Fpz C4 & M1)
    abc_harm, abc_b, abc_m = [], [], []
    for i in range(1, 9):
        aid = 500 + i
        arm = 1 if i <= 4 else 2
        age0 = float(rng.integers(38, 62))
        bmi0 = float(rng.uniform(35.5, 42.0))
        ahi0 = float(rng.uniform(32.0, 75.0))
        for vis in ["baseline", "month09"]:
            write_synthetic_edf(root / "abc" / "polysomnography" / "edfs" / vis / f"synth-abc-{vis}-{aid}.edf", ["C4", "M1"], 256, dur_sec, rng, "uV")
            write_synthetic_xml(root / "abc" / "polysomnography" / "annotations-events-nsrr" / vis / f"synth-abc-{vis}-{aid}-nsrr.xml", 45)
        abc_harm.append({"nsrrid": aid, "nsrr_age": age0, "nsrr_sex": "female" if i % 2 == 0 else "male", "nsrr_race": "white", "nsrr_bmi": bmi0, "nsrr_ahi_hp3u": ahi0})
        abc_b.append({"nsrrid": aid, "bmi": bmi0, "ahi_ap0uhp3x3u_f1t1": ahi0, "rand_treatmentarm": arm, "ess_total": 11})
        abc_m.append({
            "nsrrid": aid,
            "bmi": bmi0 - (4.2 if arm == 1 else 1.1),
            "ahi_ap0uhp3x3u_f1t1": max(4.0, ahi0 - (20.0 if arm == 1 else 8.0)),
            "rand_treatmentarm": arm,
            "ess_total": 7,
        })
    (root / "abc" / "datasets").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(abc_harm).to_csv(root / "abc" / "datasets" / "abc-baseline-harmonized-synthetic.csv", index=False)
    pd.DataFrame(abc_b).to_csv(root / "abc" / "datasets" / "abc-baseline-dataset-synthetic.csv", index=False)
    pd.DataFrame(abc_m).to_csv(root / "abc" / "datasets" / "abc-month09-dataset-synthetic.csv", index=False)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sleep_brain_age_3step_synth_") as tmp:
        troot = Path(tmp)
        raw_root = troot / "PSG_Raw"
        proc_dir = troot / "processed_brain_age"
        priv_dir = troot / "private_keys"
        res_dir = troot / "results_brain_age"
        fig_dir = troot / "figures_publication"

        print("[SMOKE TEST 0/3] Generating 100% synthetic EDF/XML/CSV directory tree...")
        build_synthetic_tree(raw_root)

        print("\n[SMOKE TEST 1/3] Running step1_local_process_data.py ...")
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "step1_local_process_data.py"), "--root", str(raw_root), "--out-dir", str(proc_dir), "--private-dir", str(priv_dir), "--workers", "2"],
            check=True,
        )

        print("\n[SMOKE TEST 2/3] Running step2_local_compute_all_results.py (all 8 variants V0..V7) ...")
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "step2_local_compute_all_results.py"), "--data-dir", str(proc_dir), "--results-dir", str(res_dir), "--num-seeds", "2", "--norm-scope", "full_train", "--max-epochs-night", "48", "--epochs", "1", "--ablation-mode", "full", "--resume"],
            check=True,
        )

        print("\n[SMOKE TEST 3/3] Running step3_local_plot_figures.py ...")
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "step3_local_plot_figures.py"), "--results-dir", str(res_dir), "--out-dir", str(fig_dir)],
            check=True,
        )

        expected_tables = [
            "table1_cohort_demographics.csv",
            "all_cohorts_brain_age_predictions.csv",
            "model_comparison_metrics.csv",
            "ed_table2b_gbdt_permutation_importance.csv",
            "ed_table3a_sex_and_age_tail_calibration.csv",
            "shhs1_osa_severity_gradient.csv",
            "ed_table3c_longitudinal_consistency.csv",
            "ed_table3d_cox_mortality_models.csv",
            "sensitivity_default_n2_audit.csv",
            "mesa_multiethnic_stratification.csv",
            "abc_rct_paired_9month_outcomes.csv",
            "ed_table4bc_abc_trial_audit.csv",
            "ablation_study_metrics.csv",
            "v1_vs_v7_bland_altman_audit.csv",
            "salience_by_sleep_stage.csv",
            "salience_by_night_cycle.csv",
            "multiseed_per_seed_metrics.csv",
            "multiseed_summary_mean_sd_ci95.csv",
            "multiseed_ensemble_vs_seed42_comparison.csv",
            "multiseed_pairwise_statistical_tests.csv",
            "salience_multiseed_seed_stability_summary.csv",
        ]
        for tbl in expected_tables:
            assert (res_dir / tbl).exists(), f"Missing expected table: {tbl}"

        expected_figs = [
            "Fig1_Normative_Calibration_and_Bias_Correction.pdf",
            "Fig2_OSA_Gradient_Longitudinal_and_Cox_Mortality.pdf",
            "Fig3_MESA_MultiEthnic_External_Validation.pdf",
            "Fig4_ABC_RCT_Assigned_Arm_and_Apnea_Associations.pdf",
            "Fig5_Salience_Gate_Pooling_Regimes.pdf",
            "Fig6_Controlled_Ablation_and_Spectra_Only_Agreement.pdf",
            "ED_Fig1_Three_Cohort_Study_Architecture.pdf",
            "ED_Fig2_Homologous_C4M1_Signal_Pipeline.pdf",
            "ED_Fig3_SleepBrainAgeTransformer_Architecture.pdf",
            "ED_Fig4_MultiSeed_Stability_and_Deep_Ensemble.pdf",
        ]
        for fg in expected_figs:
            assert (fig_dir / fg).exists(), f"Missing expected figure: {fg}"

    print("\n[ALL 3 LOCAL STEPS VERIFIED] Synthetic end-to-end execution succeeded with 0 errors!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
