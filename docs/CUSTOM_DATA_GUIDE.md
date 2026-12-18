# Using `SleepBrainAgeTransformer` on Your Own EEG / PSG Data

External researchers, sleep laboratories, and wearable EEG developers can apply our pretrained `C4–M1` models to **their own recordings** completely offline without needing NSRR datasets.

---

## 1. Choose the Right Pretrained Mode for Your Data

| Your Available Data | Recommended Model Flag | Pretrained Checkpoint Used | Required Inputs |
| :--- | :--- | :--- | :--- |
| **Raw single-channel EEG only** *(home wearable headband or un-staged EDF)* | `--model v1` *(or `--model auto`)* | `checkpoints/v1_pure_c4m1_wearable.pt` (`496,770` params) | `.edf` file (or 1D `uV` NumPy array) |
| **Clinical PSG with scored stages / events** | `--model primary` or `--model v7` | `checkpoints/primary_locked_trimodal.pt` or `v7_full_trimodal_salience.pt` (`498,050` params) | `.edf` file + `.xml` / `.csv` / `.tsv` / `.txt` annotations |

> **Clinical Scope Note:** All models were trained on homologous contralateral central-mastoid derivations (`C4–M1` / `C4–A1`) in adults aged `39–90` years. As documented in the *Nature Aging* manuscript, linear validation residualization (`BAG_adj`) eliminates overall linear age dependence (`r = -0.060` on SHHS1 Test; `r = -0.072` zero-shot on MESA), but raw predictions underpredict chronological age in octogenarians (`>= 80` years), and single-night brain-age estimates exhibit night-to-night dispersion (`SD ~ 5–7.5` years). Treat outputs as research biomarkers rather than standalone clinical diagnostics.

---

## 2. Command-Line Interface (`predict_custom_data.py`)

### A. Inspect Channels in Your EDF Files First
```bash
python predict_custom_data.py --input /path/to/your_recording.edf --inspect-channels
```

### B. Run Annotation-Free Inference on a Folder of Raw `.edf` Files
```bash
python predict_custom_data.py \
  --input /path/to/your_edf_folder/ \
  --model v1 \
  --out-csv ./my_cohort_brain_age.csv \
  --save-epoch-ser-dir ./epoch_salience_profiles/ \
  --plot-dir ./night_diagnostic_reports/
```
- Automatically detects `C4-M1`, `C4-A1`, `EEG C4-M1`, `EEG3`, `EEG` (or performs digital bipolar subtraction `C4 - M1` if `C4` and `M1` were recorded against a common reference such as `Fpz` or `Cz`).
- Automatically scales `V` / `mV` / `uV` physical units, applies zero-phase `0.3–35.0 Hz` Butterworth filtering, resamples any native sampling rate (`100–1000+ Hz`) to `100 Hz`, and computes `64`-bin Welch $\log_{10}$-PSD sequences.
- If your raw EDF includes long wake periods before sleep onset or after final awakening, pass `--auto-trim-wake` to enable spectral delta/beta edge-wake trimming.

### C. Explicit Channel Selection or Custom Bipolar Referencing
```bash
# Single pre-referenced channel with custom label:
python predict_custom_data.py --input night01.edf --channel "EEG C4-REF" --age 58.4 --out-csv night01_pred.csv

# Digital bipolar subtraction (e.g. active C4 minus ipsilateral/contralateral mastoid M1):
python predict_custom_data.py --input night01.edf --channel-pos C4 --channel-ref M1 --age 58.4 --out-csv night01_pred.csv
```

### D. Supplying Custom Sleep Stage / Event Annotations (`.csv`, `.tsv`, `.txt`, or `.xml`)
For stage-informed inference (`--model primary` or `--model v7`), provide:
1. **NSRR / Compumedics Profusion `.xml`**, OR
2. **Plain `.txt`** (one stage per line, 30 seconds per epoch: `W, N1, N2, N3, REM` or `0, 1, 2, 3, 4`), OR
3. **`.csv` / `.tsv`** with a `stage` column (and optional `epoch`, `resp_events`, `arousal_events`, `desat_events` columns):
   ```csv
   epoch,stage,resp_events,arousal_events,desat_events
   0,Wake,0,0,0
   1,N1,0,1,0
   2,N2,1,0,1
   ```

### E. Batch Cohort Manifest CSV (With Subject Chronological Ages)
Create `my_manifest.csv`:
```csv
edf_path,age,annotations_path
/data/edf/subj_001.edf,54.2,/data/stages/subj_001_stages.csv
/data/edf/subj_002.edf,71.8,
```
Then run:
```bash
python predict_custom_data.py --manifest my_manifest.csv --model auto --out-csv cohort_results.csv
```

---

## 3. Python API (`SleepBrainAgePredictor`) — Works Directly with MNE-Python & NumPy!

```python
import numpy as np
from sleep_brain_age import SleepBrainAgePredictor

# Load a sanitized pretrained checkpoint (or pass a list of 5 seed .pt files for a 5-Seed Deep Ensemble!)
predictor = SleepBrainAgePredictor.from_checkpoint("checkpoints/v1_pure_c4m1_wearable.pt")

# Option A: Predict directly from an EDF file
res = predictor.predict_edf("my_recording.edf", chronological_age=63.0)

# Option B: Predict from any 1D EEG NumPy waveform in microvolts (e.g. from MNE-Python, .mat, .fif, or .npy)
# raw_eeg_uv: 1D numpy array in microvolts (uV), sfreq: native sampling frequency in Hz
# res = predictor.predict_waveform(eeg_uv=raw_eeg_uv, sfreq=256.0, chronological_age=63.0)

print(f"Predicted Brain Age : {res.predicted_brain_age_yr:.2f} years")
print(f"Adjusted Brain Age Gap (BAG_adj) : {res.bag_adj_yr:+.2f} years")
print(f"Overnight Salience SER shape     : {res.salience_ser.shape} (mean = {res.salience_ser.mean():.2f}x)")

# Save a 300-DPI / vector overnight spectrogram + Salience SER diagnostic figure
predictor.plot_night_report(res, "my_recording_diagnostic_report.pdf")
```
