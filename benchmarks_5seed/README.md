# Verified 5-Seed (`K = 5`) & 5-Seed Deep Ensemble Reference Artifacts

This directory archives **strictly aggregate, cohort-level** statistical tables and vector figures from the `45`-model (`9` specifications × `5` independent seeds: `42, 101, 202, 303, 404`) evaluation across `8,736` recordings (`6,058` adults) under full-training-set spectral standardization (`--norm-scope full_train`).

> **NSRR Privacy Compliance:** Every individual/subject-level prediction file (`8,736`-row recording tables, `2,647`-row longitudinal pair tables, `1,465`-row subject salience tables, `492`-row test prediction tables, and `31`-row trial subject tables) has been **permanently excluded**. Only aggregate group/model summaries (`<= 45` rows per file, `0` participant identifiers) are distributed here.

## Directory Structure

### 1. `tables_csv/` (22 Aggregate Manuscript & Sensitivity Tables)
- **`table1_cohort_demographics.csv`**: Main `Table 1` across all `8` analytical partitions + `8,736`-night total archive.
- **`multiseed_ensemble_metrics.csv`**: Locked `5-Seed Deep Ensemble` performance across `Primary` and `V0`–`V7`.
- **`multiseed_summary_mean_sd_ci95.csv`**: Single-seed `Mean ± SD` and `95% CI` across `K = 5` seeds (`42, 101, 202, 303, 404`).
- **`multiseed_per_seed_metrics.csv`**: Aggregate metrics for each of the `45` (`9 × 5`) individual model trainings.
- **`multiseed_ensemble_vs_seed42_comparison.csv`** & **`multiseed_pairwise_statistical_tests.csv`**: Deep Ensemble variance-reduction gains and paired seed/subject statistical tests.
- **`ablation_metrics_summary.csv`**, **`ablation_study_metrics.csv`**, & **`v1_vs_v7_bland_altman_audit.csv`**: `Extended Data Table 5`, paired `Delta MAE` `95% CIs` vs `V7`, Bland–Altman `95% LoA`, and `2,000`-bootstrap longitudinal `Delta r`.
- **`ed_table2b_gbdt_permutation_importance.csv`**: `Extended Data Table 2B` (`15`-repeat permutation importance across all `40` tabular sleep features).
- **`ed_table3a_sex_and_age_tail_calibration.csv`** & **`sensitivity_default_n2_audit.csv`**: `Extended Data Table 3A` sex/decade/octogenarian (`>= 80 yr`) tail audit and legacy default-N2 exclusion check.
- **`shhs1_osa_severity_gradient.csv`** & **`multiseed_unseen_shhs1_osa_strata.csv`**: `Extended Data Table 3B` unseen SHHS1 (`n = 3,011`) right-open AHI strata (`[0,5), [5,15), [15,30), >=30`).
- **`ed_table3c_longitudinal_consistency.csv`** & **`ed_table3d_cox_mortality_models.csv`**: `Extended Data Table 3C–D` `5.20`-year paired rank consistency (`n = 1,366` unseen & `2,647` total pairs) and multivariable Breslow Cox survival models (`n = 2,995`, `806` deaths, Harrell's `C`, default-N2 exclusion, `2-yr` landmark).
- **`mesa_multiethnic_stratification.csv`**: `Extended Data Table 4A` zero-shot MESA (`n = 214`) subgroup error, `95% CIs`, Kruskal–Wallis, and conditional ANCOVA.
- **`ed_table4bc_abc_trial_audit.csv`**: `Extended Data Table 4B–C` randomized ABC trial (`n = 31` pairs) complete-case assigned-arm contrasts and Leave-One-Out (`n = 30`) sensitivity regression.
- **`salience_by_sleep_stage.csv`**, **`salience_by_night_cycle.csv`**, **`salience_multiseed_per_seed_stage_cycle.csv`**, & **`salience_multiseed_seed_stability_summary.csv`**: `Extended Data Table 6` multi-seed Salience Enrichment Ratio (`SER`) distributions across sleep stages and overnight quartiles.

### 2. `tables_latex/` (3 Ready-to-Compile LaTeX Summary Tables)
- `multiseed_latex_summary_table.tex`, `ablation_table_q1.tex`, `salience_table_nature_aging.tex`.

### 3. `figures_pdf/` (10 Editable Vector PDF Figures)
- Main `Fig1`–`Fig6` and `Extended Data Fig1`–`ED_Fig4` (including the 4-panel Multi-Seed Reproducibility & 5-Seed Deep Ensemble benchmark `ED_Fig4_MultiSeed_Stability_and_Deep_Ensemble.pdf`).
