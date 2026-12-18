# Data Governance, NSRR Compliance & Checkpoint Security Architecture

## 1. Zero Public Patient Data Guarantee
This repository distributes **zero individual-level clinical records, polysomnographic waveforms, hypnograms, or subject-level predictions**. All primary datasets analyzed in the *Nature Aging* study—the **Sleep Heart Health Study (`shhs`, `v0.21.0`)**, **Multi-Ethnic Study of Atherosclerosis Sleep Ancillary Study (`mesa`, `v0.8.0`)**, and **Apnea Bariatric Surgery versus CPAP trial (`abc`, `v0.4.0`, DOI `10.25822/nx52-bc11`)**—are governed by formal Data Use Agreements (DUAs) administered by the National Sleep Research Resource ([https://sleepdata.org](https://sleepdata.org)).

## 2. Strict `weights_only=True` Pretrained Checkpoints (`checkpoints/`)
To allow peer reviewers to audit the exact trained networks without accessing restricted patient data—and to enable external researchers to apply the models directly to **their own** clinical or wearable EEG recordings—this repository includes sanitized pretrained PyTorch weights under `checkpoints/`:

1. **`checkpoints/v1_pure_c4m1_wearable.pt`** (`496,770` trainable parameters): Annotation-free `C4–M1` Spectra-Only Transformer (`V1`). Requires **only** a single-channel EEG waveform (`0` sleep stage or respiratory event inputs).
2. **`checkpoints/primary_locked_trimodal.pt`** (`498,050` trainable parameters): Primary locked Tri-Modal `SleepBrainAgeTransformer` (`C4–M1` spectra + 5 AASM sleep stages + 3 nocturnal event channels, leading 1,200-epoch window).
3. **`checkpoints/v7_full_trimodal_salience.pt`** (`498,050` trainable parameters): Unified controlled Tri-Modal Salience Gate Transformer (`V7`, sleep-midpoint 1,200-epoch window with pre/post-`Conv1D` boundary zero-masking).

### Security & Privacy Invariants Enforced on Every Checkpoint
Every `.pt` file in `checkpoints/` is verified by `scripts/audit_repo_and_checkpoints.py` and `evaluate_checkpoints.py --verify-only` against four mandatory invariants:
- **Safe Unpickling (`torch.load(..., weights_only=True)`)**: Contains **only** native PyTorch `float32` weight tensors and primitive Python scalars/dictionaries (zero NumPy objects, zero custom classes, zero executable pickle opcodes).
- **Zero Subject-Level Vectors**: Automated tensor-shape scanning rejects any tensor whose dimensions match cohort or partition sample sizes (`31, 39, 47, 78, 214, 491, 492, 1,366, 2,291, 2,647, 2,995, 3,011, 5,793, 6,058, 8,736`).
- **Aggregate Population Moments Only**: Spectral standardization moments (`spec_mean`, `spec_std`) consist solely of two `64`-element population summary vectors estimated across `2,291` training nights, paired with scalar validation bias coefficients (`val_bias_alpha`, `val_bias_beta`).
- **Cryptographic Integrity**: SHA-256 digests are locked in `checkpoints/CHECKPOINT_MANIFEST.json` and checked automatically in GitHub Actions CI.

## 3. Pre-Push Audit Command
Always run the automated security gate prior to `git commit` or `git push`:
```bash
python scripts/audit_repo_and_checkpoints.py
```
