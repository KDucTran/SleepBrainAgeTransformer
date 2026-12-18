# Verified 5-Seed Reproducibility & 5-Seed Deep Ensemble Benchmarks

All figures below are **cohort-level aggregate summary statistics** (`zero` participant-level records or identifiers) computed across **`K = 5` independent random initializations (`seeds = [42, 101, 202, 303, 404]`, `45` total model trainings)** on `8,736` harmonized polysomnography recordings (`SHHS1 n = 5,793`, `SHHS2 n = 2,651`, `MESA Exam 5 n = 214`, `ABC Trial n = 78`) using **full-training-set 64-bin spectral standardization (`--norm-scope full_train`)** and **validation-frozen linear age-bias residualization**.

---

## 1. Cross-Cohort Accuracy, Longitudinal Rank Stability & All-Cause Mortality (`K = 5` Seeds vs `5-Seed Deep Ensemble`)

| Variant | Trainable Params | SHHS1 Test MAE (`Mean ± SD` / `95% CI`) | SHHS1 Ensemble MAE (`MedAE` / `$r$`) | MESA Zero-Shot MAE (`Mean ± SD` -> **Ensemble**) | Unseen 5.2-Yr Rank `$r$` (`Mean ± SD` -> **Ensemble**) | Adjusted Cox HR per `+5 yr` (`Mean ± SD` -> **Ensemble**, `$p$`) | Harrell's `$C$` (Ens.) | 2-Yr Landmark HR (Ens., `$p$`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Primary (`Leading 1,200`)** | 498,050 | `6.12 ± 0.10` (`6.00–6.24`) | **5.55 yr** (`4.41` / `0.778`) | `6.26 ± 0.32` -> **5.57 yr** (`r = 0.647`, ANCOVA `p = 0.887`) | `0.476 ± 0.024` -> **0.576** | `1.101 ± 0.014` -> **1.135** (`2.08e-4`, `1-SD HR = 1.156`) | `0.7688` | **1.138** (`2.76e-4`) |
| **V0: 40-Feat GBDT** | — | `7.74 ± 0.00` | **7.74 yr** (`6.63` / `0.533`) | `7.01 ± 0.00` -> **7.01 yr** (`r = 0.391`, ANCOVA `p = 0.204`) | `0.416 ± 0.000` -> **0.416** | `1.114 ± 0.000` -> **1.114** (`1.49e-3`, `1-SD HR = 1.123`) | `0.7689` | **1.108** (`3.83e-3`) |
| **V1: Spectra-Only C4–M1** | 496,770 | `6.68 ± 0.08` (`6.57–6.78`) | **6.11 yr** (`4.93` / `0.727`) | `6.77 ± 0.45` -> **6.15 yr** (`r = 0.537`, ANCOVA `p = 0.553`) | `0.520 ± 0.051` -> **0.609** | `1.058 ± 0.036` -> **1.071** (`4.10e-2`, `20%` seeds `p<=0.05`) | `0.7674` | **1.074** (`4.25e-2`) |
| **V2: Spectra + 5 Stages** | 497,538 | `6.04 ± 0.12` (`5.89–6.19`) | **5.54 yr** (`4.68` / `0.790`) | `6.23 ± 0.23` -> **5.63 yr** (`r = 0.639`, ANCOVA `p = 0.714`) | `0.464 ± 0.049` -> **0.561** | `1.097 ± 0.025` -> **1.141** (`3.14e-4`, `100%` seeds `p<=0.05`) | `0.7686` | **1.153** (`2.04e-4`) |
| **V3: w/o Conv1D Stem** | 416,002 | `6.10 ± 0.17` (`5.89–6.31`) | **5.57 yr** (`4.42` / `0.776`) | `6.36 ± 0.13` -> **5.82 yr** (`r = 0.647`, ANCOVA `p = 0.733`) | `0.490 ± 0.043` -> **0.581** | `1.096 ± 0.021` -> **1.127** (`4.51e-4`, `100%` seeds `p<=0.05`) | `0.7686` | **1.132** (`4.84e-4`) |
| **V4: w/o Positional Enc.** | 498,050 | `6.04 ± 0.24` (`5.74–6.34`) | **5.55 yr** (`4.76` / `0.785`) | `6.16 ± 0.27` -> **5.74 yr** (`r = 0.623`, ANCOVA `p = 0.893`) | `0.537 ± 0.034` -> **0.621** | `1.117 ± 0.012` -> **1.148** (`7.80e-5`, `100%` seeds `p<=0.05`) | `0.7691` | **1.154** (`8.90e-5`) |
| **V5: w/o Self-Attention** | 100,610 | `6.40 ± 0.09` (`6.29–6.52`) | **5.87 yr** (`4.83` / `0.757`) | `6.34 ± 0.46` -> **5.81 yr** (`r = 0.599`, ANCOVA `p = 0.947`) | `0.534 ± 0.061` -> **0.615** | `1.087 ± 0.038` -> **1.115** (`2.40e-3`, `80%` seeds `p<=0.05`) | `0.7681` | **1.119** (`2.66e-3`) |
| **V6: Uniform Mean Pool** | 497,921 | `6.29 ± 0.07` (`6.20–6.38`) | **5.87 yr** (`4.75` / `0.750`) | `6.30 ± 0.32` -> **5.68 yr** (`r = 0.610`, ANCOVA `p = 0.982`) | `0.539 ± 0.050` -> **0.612** | `1.096 ± 0.016` -> **1.122** (`1.02e-3`, `100%` seeds `p<=0.05`) | `0.7685` | **1.135** (`5.81e-4`) |
| **V7: Full Tri-Modal** | 498,050 | `6.15 ± 0.10` (`6.02–6.28`) | **5.70 yr** (`4.77` / `0.776`) | `6.22 ± 0.33` -> **5.71 yr** (`r = 0.627`, ANCOVA `p = 0.848`) | `0.516 ± 0.065` -> **0.612** | `1.091 ± 0.021` -> **1.128** (`7.91e-4`, `100%` seeds `p<=0.05`) | `0.7685` | **1.138** (`6.26e-4`) |

---

## 2. Pairwise Architectural Contrasts & Bland–Altman Agreement (`K = 5` Matched Seeds)

| Architectural Contrast | Matched-Seed $\Delta\text{MAE}$ (`Mean ± SD`) | Seed Paired-$t$ `$p$` | 5-Seed Ensemble $\Delta\text{MAE}$ | Subject Paired-$t$ `$p$` | Ensemble Mean `$|A - B|$` | Bland–Altman Bias (`95% LoA`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Primary vs V0 40-Feature GBDT** | `-1.62 ± 0.10 yr` | `3.00e-6` | `-2.19 yr` | `3.47e-18` | `5.26 yr` | `-0.74 yr` (`-13.69` to `+12.20 yr`) |
| **V7 Full Tri-Modal vs V1 Spectra-Only** | `-0.52 ± 0.17 yr` | `2.29e-3` | `-0.42 yr` | `2.76e-3` | `2.62 yr` | `-0.02 yr` (`-6.80` to `+6.75 yr`) |
| **V2 Bi-Modal vs V1 Spectra-Only** | `-0.64 ± 0.15 yr` | `6.69e-4` | `-0.57 yr` | `2.12e-4` | `3.00 yr` | `+0.17 yr` (`-7.17` to `+7.51 yr`) |
| **V7 Salience Gate vs V6 Mean Pool** | `-0.14 ± 0.12 yr` | `6.89e-2` | `-0.17 yr` | `5.23e-2` | `1.62 yr` | `-0.11 yr` (`-4.15` to `+3.93 yr`) |
| **V7 Full Tri-Modal vs V5 w/o Self-Attn** | `-0.25 ± 0.09 yr` | `3.57e-3` | `-0.17 yr` | `1.51e-1` | `2.38 yr` | `-0.29 yr` (`-6.20` to `+5.63 yr`) |
| **V7 Full Tri-Modal vs V3 w/o Conv1D** | `+0.05 ± 0.21 yr` | `6.02e-1` | `+0.13 yr` | `2.55e-1` | `2.09 yr` | `+0.52 yr` (`-4.53` to `+5.58 yr`) |

---

## 3. Unseen SHHS1 Obstructive Sleep Apnea Dose–Response (`n = 3,011`, Right-Open AHI Strata, 5-Seed Ensemble)

| Right-Open AHI Stratum | `$N$` | Primary Ensemble `BAG_adj` (`95% CI`) | V7 Tri-Modal Ensemble `BAG_adj` (`95% CI`, `$p$` vs `<5`) | V1 Spectra-Only Ensemble `BAG_adj` (`95% CI`, `$p$` vs `<5`) |
| :--- | :---: | :---: | :---: | :---: |
| **None (`[0, 5)`)** | 394 | `+0.36 yr` (`-0.19` to `+0.91`) | `+0.01 yr` (`-0.54` to `+0.56`, ref.) | `+0.11 yr` (`-0.49` to `+0.71`, ref.) |
| **Mild (`[5, 15)`)** | 621 | `+1.02 yr` (`+0.57` to `+1.48`) | `+0.98 yr` (`+0.54` to `+1.42`, `p = 7.26e-3`) | `+0.68 yr` (`+0.21` to `+1.16`, `p = 0.144`) |
| **Moderate (`[15, 30)`)** | 1,237 | `+1.75 yr` (`+1.44` to `+2.07`) | `+1.69 yr` (`+1.38` to `+2.00`, `p = 2.77e-7`) | `+0.80 yr` (`+0.47` to `+1.13`, `p = 4.98e-2`) |
| **Severe (`>= 30`)** | 759 | `+3.16 yr` (`+2.75` to `+3.58`) | `+3.38 yr` (`+2.98` to `+3.77`, `p = 4.70e-21`) | `+1.36 yr` (`+0.92` to `+1.81`, `p = 1.05e-3`) |

- **Zero-Shot MESA Exam 5 (`n = 214`) 5-Seed Ensemble MAE by Race/Ethnicity**:
  - **Primary 5-Seed Ensemble (`5.57 yr` overall, conditional ANCOVA `p = 0.887`)**: Chinese-American (`n = 17`): `4.81 yr` | White (`n = 83`): `5.28 yr` | Hispanic (`n = 59`): `5.41 yr` | Black (`n = 55`): `6.41 yr`.
  - **V7 Full Tri-Modal 5-Seed Ensemble (`5.71 yr` overall, conditional ANCOVA `p = 0.848`)**: Chinese-American: `4.38 yr` | White: `5.40 yr` | Hispanic: `5.78 yr` | Black: `6.53 yr`.

---

## 4. Two-Regime Neurobiological Salience Gate Reproducibility Across `K = 5` Seeds (`SER_t = L_valid * alpha_t`)

| Cohort | Model (`K = 5` Seeds) | Wake `SER` (`Budget %`) | N1 `SER` (`Budget %`) | N2 `SER` (`Budget %`) | N3 `SER` (`Budget %`) | REM `SER` (`Budget %`) | Late-Night `Q4 SER` | Complete-Stage Friedman $\chi^2$ (`$p$`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SHHS1 Test (`n = 492`)** | **V1 Spectra-Only C4–M1** | `0.27 ± 0.23x` (`5.9%`) | `0.65 ± 0.25x` (`2.5%`) | **`1.96 ± 0.21x` (`82.0%`)** | `0.17 ± 0.08x` (`3.3%`) | `0.47 ± 0.20x` (`6.3%`) | **`1.51 ± 0.11x`** | `912.86` (`2.73e-196`) |
| **SHHS1 Test (`n = 492`)** | **V7 Full Tri-Modal** | **`2.07 ± 1.30x` (`41.4%`)** | `1.21 ± 1.82x` (`4.1%`) | `0.19 ± 0.21x` (`8.8%`) | `1.21 ± 2.67x` (`11.7%`) | **`2.29 ± 1.88x` (`34.0%`)** | **`1.36 ± 0.56x`** | `1,119.13` (`5.41e-241`) |
| **Unseen Severe OSA (`n = 759`)** | **V1 Spectra-Only C4–M1** | `0.43 ± 0.26x` (`10.7%`) | `0.63 ± 0.17x` (`3.0%`) | **`1.74 ± 0.19x` (`77.5%`)** | `0.20 ± 0.10x` (`2.6%`) | `0.57 ± 0.15x` (`6.2%`) | **`1.49 ± 0.12x`** | — |
| **Unseen Severe OSA (`n = 759`)** | **V7 Full Tri-Modal** | **`2.09 ± 1.16x` (`47.9%`)** | `1.16 ± 1.66x` (`4.7%`) | `0.26 ± 0.31x` (`12.4%`) | `1.28 ± 2.84x` (`9.2%`) | **`2.09 ± 1.84x` (`25.9%`)** | **`1.41 ± 0.55x`** | — |
| **MESA Zero-Shot (`n = 214`)** | **V1 Spectra-Only C4–M1** | `0.47 ± 0.27x` (`13.5%`) | `0.92 ± 0.22x` (`8.8%`) | **`1.74 ± 0.24x` (`68.4%`)** | `0.20 ± 0.08x` (`1.6%`) | `0.63 ± 0.15x` (`7.7%`) | **`1.21 ± 0.06x`** (`Q3: 1.36x`) | — |
| **MESA Zero-Shot (`n = 214`)** | **V7 Full Tri-Modal** | **`1.84 ± 0.80x` (`50.1%`)** | `0.67 ± 0.93x` (`5.4%`) | `0.28 ± 0.33x` (`11.3%`) | `1.63 ± 3.63x` (`8.3%`) | **`2.02 ± 1.84x` (`24.9%`)** | **`1.52 ± 0.67x`** | — |
