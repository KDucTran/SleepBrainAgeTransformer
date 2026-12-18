# SleepBrainAgeTransformer

Official privacy-preserving, **zero-patient-data** Python & PyTorch repository for:

> **Single-channel sleep electroencephalography estimates brain age across cohorts and associates with mortality and sleep apnea**

[![Zero Patient Data](https://img.shields.io/badge/NSRR_Privacy-Zero_Patient_Data-0f766e)](#4-privacy--checkpoint-security-architecture)
[![PyTorch weights_only=True](https://img.shields.io/badge/Checkpoints-weights__only%3DTrue_Verified-1e4e79)](#2-verify-pretrained-checkpoints-without-public-data)
[![Local Offline Execution](https://img.shields.io/badge/Execution-100%25_Local_Offline-334155)](#3-reproduce-manuscript-results-with-nsrr-credentials)

This repository is engineered around **three strict design guarantees**:
1. **Use Pretrained Models on Your Own EEG/PSG Data Out-of-the-Box**: External researchers can immediately run brain-age estimation, validation-frozen age-gap calibration ($\mathrm{BAG}_{\mathrm{adj}}$), and per-epoch Salience Enrichment Ratio ($\mathrm{SER}_t$) profiling on **their own clinical `.edf` files, home wearable EEG recordings, or NumPy/MNE waveforms** via `predict_custom_data.py` or the `sleep_brain_age` Python SDK—including **annotation-free inference (`V1` Spectra-Only)** when sleep staging is unavailable.
2. **Checkpoint-Only Public Verification (`Zero Patient Data`)**: All distributed model files in `checkpoints/` are sanitized into strict PyTorch `weights_only=True` tensors containing **only** neural parameters and 64-bin training spectral standardization moments (`0` participant IDs, `0` waveforms, `0` subject-level rows). Anyone can audit checkpoint integrity, exact parameter counts, and mathematical forward-pass invariants in `< 5` seconds via `python evaluate_checkpoints.py --verify-only`.
3. **Full 100% Local Reproduction for Approved NSRR Investigators**: Investigators holding approved National Sleep Research Resource ([https://sleepdata.org](https://sleepdata.org)) credentials for **SHHS**, **MESA**, and **ABC** can either evaluate frozen checkpoints directly (`evaluate_checkpoints.py --data-dir ...`) or re-run the entire 3-step pipeline (`step1` $\to$ `step2` 5-Seed + Deep Ensemble $\to$ `step3` vector PDF figures) locally on their own hard drive.

---

## Verified 5-Seed (`Mean ± SD`) & 5-Seed Deep Ensemble Benchmarks (`8,736` Nights, `6,058` Adults)

Complete aggregate reference tables (`22` CSVs + `3` LaTeX tables) and all `10` publication vector PDF figures (`Fig1`–`Fig6`, `ED_Fig1`–`ED_Fig4`) from the `45`-run (`9` models × `5` seeds) benchmark are included in [`benchmarks_5seed/`](benchmarks_5seed/README.md) and summarized in [`docs/VERIFIED_5SEED_BENCHMARKS.md`](docs/VERIFIED_5SEED_BENCHMARKS.md) (`0` subject-level rows).

| Model / Controlled Variant | Params | SHHS1 Test MAE: 5-Seed Mean ± SD (**5-Seed Ensemble**) | MESA Zero-Shot MAE: 5-Seed Mean ± SD (**5-Seed Ensemble**) | Unseen 5.2-Yr Rank $r$: Mean ± SD (**Ensemble**) | Adjusted Cox Mortality HR (+5 yr): Mean ± SD (**Ensemble**) | Seeds Cox $p \le 0.05$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Primary (Leading 1,200-ep)** | `498,050` | `6.12 ± 0.10` (**5.55 yr**) | `6.26 ± 0.32` (**5.57 yr**) | `0.476 ± 0.024` (**0.576**) | `1.101 ± 0.014` (**1.135**, $p = 2.08 \times 10^{-4}$) | **100% (5/5)** |
| **V7: Full Tri-Modal Salience** | `498,050` | `6.15 ± 0.10` (**5.70 yr**) | `6.22 ± 0.33` (**5.71 yr**) | `0.516 ± 0.065` (**0.612**) | `1.091 ± 0.021` (**1.128**, $p = 7.91 \times 10^{-4}$) | **100% (5/5)** |
| **V2: Bi-Modal (Spectra + Stage)** | `497,538` | `6.04 ± 0.12` (**5.54 yr**) | `6.23 ± 0.23` (**5.63 yr**) | `0.464 ± 0.049` (**0.561**) | `1.097 ± 0.025` (**1.141**, $p = 3.14 \times 10^{-4}$) | **100% (5/5)** |
| **V3: w/o 2.5-min Conv1D Stem** | `498K→416,002` | `6.10 ± 0.17` (**5.57 yr**) | `6.36 ± 0.13` (**5.82 yr**) | `0.490 ± 0.043` (**0.581**) | `1.096 ± 0.021` (**1.127**, $p = 4.51 \times 10^{-4}$) | **100% (5/5)** |
| **V4: w/o Positional Encoding** | `498,050` | `6.04 ± 0.24` (**5.55 yr**) | `6.16 ± 0.27` (**5.74 yr**) | `0.537 ± 0.034` (**0.621**) | `1.117 ± 0.012` (**1.148**, $p = 7.80 \times 10^{-5}$) | **100% (5/5)** |
| **V6: Uniform Masked Mean Pool** | `497,921` | `6.29 ± 0.07` (**5.87 yr**) | `6.30 ± 0.32` (**5.68 yr**) | `0.539 ± 0.050` (**0.612**) | `1.096 ± 0.016` (**1.122**, $p = 1.02 \times 10^{-3}$) | **100% (5/5)** |
| **V5: w/o Global Self-Attention** | `100,610` | `6.40 ± 0.09` (**5.87 yr**) | `6.34 ± 0.46` (**5.81 yr**) | `0.534 ± 0.061` (**0.615**) | `1.087 ± 0.038` (**1.115**, $p = 2.40 \times 10^{-3}$) | 80% (4/5) |
| **V1: Pure C4–M1 Spectra-Only** | `496,770` | `6.68 ± 0.08` (**6.11 yr**) | `6.77 ± 0.45` (**6.15 yr**) | `0.520 ± 0.051` (**0.609**) | `1.058 ± 0.036` (**1.071**, $p = 0.041$) | **20% (1/5)** |
| **V0: 40-Feature Tabular GBDT** | `0` | `7.74 ± 0.00` (**7.74 yr**) | `7.01 ± 0.00` (**7.01 yr**) | `0.416 ± 0.000` (**0.416**) | `1.114 ± 0.000` (**1.114**, $p = 1.49 \times 10^{-3}$) | 100% (det.) |

---

## Installation

```bash
git clone https://github.com/<your-org>/SleepBrainAgeTransformer.git
cd SleepBrainAgeTransformer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

---

## 1. Use Pretrained Models on Your Own EEG / EDF Data

See [`docs/CUSTOM_DATA_GUIDE.md`](docs/CUSTOM_DATA_GUIDE.md) for full details on custom EDF channels, digital bipolar referencing (`C4 - M1`), CSV/TSV/XML sleep stage files, and MNE-Python / NumPy arrays.

### Quick Demo (Generates a Synthetic 7-Hour `.edf` & Runs Inference + Diagnostic Plots)
```bash
python examples/demo_custom_edf_inference.py
```

### Run on Your Own `.edf` File or Folder (No Sleep Staging Needed!)
```bash
# Annotation-free Spectra-Only (V1) inference on any raw C4-M1 EDF file or folder:
python predict_custom_data.py \
  --input /path/to/your_edfs/ \
  --model v1 \
  --out-csv my_brain_age_predictions.csv \
  --plot-dir my_night_reports/

# Digital bipolar subtraction (e.g. common-referenced C4 and M1 channels) + chronological age:
python predict_custom_data.py \
  --input subject01.edf \
  --channel-pos C4 --channel-ref M1 \
  --age 63.5 \
  --out-csv subject01_prediction.csv

# Stage-informed inference when you also have a sleep stage CSV/TSV/TXT or Profusion/NSRR XML:
python predict_custom_data.py \
  --input subject01.edf \
  --annotations subject01_stages.csv \
  --model primary \
  --age 63.5 \
  --out-csv subject01_trimodal.csv
```

### 5-Line Python SDK (`SleepBrainAgePredictor`)
```python
from sleep_brain_age import SleepBrainAgePredictor

predictor = SleepBrainAgePredictor.from_checkpoint("checkpoints/v1_pure_c4m1_wearable.pt")
res = predictor.predict_edf("subject01.edf", chronological_age=63.5)
print(f"Predicted Brain Age: {res.predicted_brain_age_yr:.2f} yr | BAG_adj: {res.bag_adj_yr:+.2f} yr")
predictor.plot_night_report(res, "subject01_report.pdf")
```

---

## 2. Verify Pretrained Checkpoints Without Public Data

Reviewers and users without NSRR access can verify all sanitized checkpoints (`weights_only=True` safety, SHA-256 manifest match, exact parameter counts, forward-pass Salience `SER` invariants, and zero patient data) directly:

```bash
python scripts/audit_repo_and_checkpoints.py
python evaluate_checkpoints.py --verify-only
```

---

## 3. Reproduce Manuscript Results (With NSRR Credentials)

Approved NSRR credential holders who have downloaded **SHHS**, **MESA**, and **ABC** locally can reproduce results via **fast checkpoint evaluation** (no retraining) or **full 5-seed training from scratch**:

### Option A — Fast Checkpoint Evaluation on Local Private Data (No Retraining)
```bash
# 1. Harmonize local NSRR EDFs/XMLs into anonymized local tensors (keeps raw IDs isolated in private_keys/)
python step1_local_process_data.py --root "/Volumes/My Passport/PSG SleepData Datasets" --resume

# 2. Evaluate frozen checkpoints directly and output ONLY aggregate cohort metrics
python evaluate_checkpoints.py \
  --data-dir "/Volumes/My Passport/PSG SleepData Datasets/processed_brain_age" \
  --out-dir "/Volumes/My Passport/PSG SleepData Datasets/checkpoint_eval_summary"
```

### Option B — Full 5-Seed + 5-Seed Deep Ensemble Training & Publication Figures
```bash
# Train all 9 specifications x 5 seeds (42, 101, 202, 303, 404) under full-training-set spectral normalization
python step2_local_compute_all_results.py \
  --data-dir "/Volumes/My Passport/PSG SleepData Datasets/processed_brain_age" \
  --results-dir "/Volumes/My Passport/PSG SleepData Datasets/results_brain_age" \
  --num-seeds 5 --norm-scope full_train --resume

# Export sanitized weights_only=True 5-Seed Deep Ensemble bundles into checkpoints/ (optional author step)
python scripts/export_sanitized_checkpoints.py \
  --results-dir "/Volumes/My Passport/PSG SleepData Datasets/results_brain_age"

# Render all 6 Main Figures + 4 Extended Data Figures (editable vector PDF + 600-DPI PNG)
python step3_local_plot_figures.py \
  --results-dir "/Volumes/My Passport/PSG SleepData Datasets/results_brain_age" \
  --out-dir "/Volumes/My Passport/PSG SleepData Datasets/figures_publication"
```

---

## 4. Privacy & Checkpoint Security Architecture

See [`DATA_PRIVACY_AND_NSRR_COMPLIANCE.md`](DATA_PRIVACY_AND_NSRR_COMPLIANCE.md). Always run `python scripts/audit_repo_and_checkpoints.py` before pushing to GitHub (also enforced automatically on every push/PR via `.github/workflows/ci_checkpoint_and_privacy.yml`).
