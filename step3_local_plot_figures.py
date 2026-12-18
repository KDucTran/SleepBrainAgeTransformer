#!/usr/bin/env python3
"""
Step 3 (100% LOCAL HARD-DRIVE EDITION — Nature Aging Publication & Extended Data Figure Suite):
Generates all editable vector PDF and 600-DPI PNG figures directly on your local hard drive
from the local `results_brain_age/` directory produced by `step2_local_compute_all_results.py`.

Zero cloud dependency, zero external browser/network access, and zero raw patient ID exposure!

Generated Publication Figures (Vector PDF + 600-DPI PNG):
  - Fig1_Normative_Calibration_and_Bias_Correction.{pdf,png}         (3 panels: a, b, c)
  - Fig2_OSA_Gradient_Longitudinal_and_Cox_Mortality.{pdf,png}       (3 panels: a, b, c)
  - Fig3_MESA_MultiEthnic_External_Validation.{pdf,png}              (3 panels: a, b, c)
  - Fig4_ABC_RCT_Assigned_Arm_and_Apnea_Associations.{pdf,png}       (3 panels: a, b, c)
  - Fig5_Salience_Gate_Pooling_Regimes.{pdf,png}                     (3 panels: a, b, c)
  - Fig6_Controlled_Ablation_and_Spectra_Only_Agreement.{pdf,png}    (3 panels: a, b, c)
  - ED_Fig1_Three_Cohort_Study_Architecture.{pdf,png}
  - ED_Fig2_Homologous_C4M1_Signal_Pipeline.{pdf,png}
  - ED_Fig3_SleepBrainAgeTransformer_Architecture.{pdf,png}
"""

import argparse
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np
import pandas as pd
from scipy import stats

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.6,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})

PALETTE = {
    "navy": "#1E4E79",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#117864",
    "mint": "#2A8C76",
    "amber": "#E69F00",
    "vermilion": "#D55E00",
    "crimson": "#C0394B",
    "purple": "#CC79A7",
    "slate": "#5D6D7E",
}

RACE_COLORS = {
    "White": "#0072B2",
    "Black": "#D55E00",
    "Hispanic": "#009E73",
    "Chinese-American": "#CC79A7",
    "Other/Multiple": "#7F8C8D",
}

ARM_LABELS = {
    1: "Assigned Gastric Banding",
    1.0: "Assigned Gastric Banding",
    "1": "Assigned Gastric Banding",
    "1.0": "Assigned Gastric Banding",
    2: "Assigned CPAP (Off-Mask)",
    2.0: "Assigned CPAP (Off-Mask)",
    "2": "Assigned CPAP (Off-Mask)",
    "2.0": "Assigned CPAP (Off-Mask)",
}

STAGE_ORDER = ["Wake", "N1", "N2", "N3", "REM"]
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PSG_ROOT = Path("/Volumes/My Passport/PSG SleepData Datasets")


def format_pval(p: float) -> str:
    if not np.isfinite(p):
        return "p = N/A"
    if p < 1e-4:
        return f"p = {p:.2e}"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def is_writable_dir(folder: Path) -> bool:
    probe = folder
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return os.access(probe, os.W_OK)


def resolve_local_results_dir(explicit_input: str) -> Path:
    """Locate the local `results_brain_age/` directory produced by Step 2."""
    if explicit_input:
        inp = Path(explicit_input).expanduser().resolve()
        if not inp.is_dir():
            raise FileNotFoundError(f"Results directory not found: {inp}")
        return inp

    candidates: List[Path] = [
        DEFAULT_PSG_ROOT / "results_brain_age",
        SCRIPT_DIR / "PSG SleepData Datasets" / "results_brain_age",
        SCRIPT_DIR / "results_brain_age",
        SCRIPT_DIR.parent / "results_brain_age",
        Path("/Volumes/My Passport/results_brain_age"),
    ]
    if Path.cwd() != Path("/"):
        candidates.append(Path.cwd() / "results_brain_age")

    for cand in candidates:
        if cand.is_dir() and os.access(cand, os.R_OK) and (cand / "all_cohorts_brain_age_predictions.csv").exists():
            return cand

    raise FileNotFoundError(
        "\n[ERROR] Could not locate local 'results_brain_age/' folder!\n"
        "  -> Run Step 2 first: python step2_local_compute_all_results.py\n"
        "  -> Or pass --results-dir \"/path/to/results_brain_age\""
    )


def resolve_out_dir(explicit_out: str, results_dir: Path) -> Path:
    if explicit_out:
        out = Path(explicit_out).expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        return out

    candidates: List[Path] = []
    if is_writable_dir(results_dir.parent):
        candidates.append(results_dir.parent / "figures_publication")
    if DEFAULT_PSG_ROOT.exists() and is_writable_dir(DEFAULT_PSG_ROOT):
        candidates.append(DEFAULT_PSG_ROOT / "figures_publication")
    if is_writable_dir(SCRIPT_DIR):
        candidates.append(SCRIPT_DIR / "figures_publication")
    if Path.cwd() != Path("/") and is_writable_dir(Path.cwd()):
        candidates.append(Path.cwd() / "figures_publication")
    candidates.append(Path.home() / "Documents" / "figures_publication")

    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        except OSError:
            continue

    fallback = Path(tempfile.gettempdir()) / "figures_publication"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def save_dual_format(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {stem}.pdf & {stem}.png")


def format_mesa_race(raw_val) -> str:
    if pd.isna(raw_val):
        return "Other/Multiple"
    s = str(raw_val).strip().lower()
    if s in {"white", "1", "1.0", "caucasian"}:
        return "White"
    if "black" in s or "african" in s or s in {"3", "3.0"}:
        return "Black"
    if "hispanic" in s or "latino" in s or s in {"4", "4.0"}:
        return "Hispanic"
    if "asian" in s or "chinese" in s or s in {"2", "2.0"}:
        return "Chinese-American"
    return "Other/Multiple"


def format_abc_arm(raw_val) -> str:
    if raw_val in ARM_LABELS:
        return ARM_LABELS[raw_val]
    s = str(raw_val).strip()
    if s in ARM_LABELS:
        return ARM_LABELS[s]
    if "surg" in s.lower() or "lgb" in s.lower() or "band" in s.lower():
        return "Assigned Gastric Banding"
    if "cpap" in s.lower():
        return "Assigned CPAP (Off-Mask)"
    return f"Arm {s}"


def add_ols_trend(ax, x: np.ndarray, y: np.ndarray, color: str, label: Optional[str] = None) -> Tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    if len(xv) < 3 or np.unique(xv).size < 2:
        return np.nan, float(np.mean(np.abs(yv - xv))) if len(xv) else np.nan

    slope, intercept = np.polyfit(xv, yv, deg=1)
    xs = np.linspace(float(xv.min()), float(xv.max()), 100)
    ys = slope * xs + intercept
    ax.plot(xs, ys, color=color, lw=1.8, label=label)

    n = len(xv)
    if n > 3:
        resid = yv - (slope * xv + intercept)
        s_err = np.sqrt(np.sum(resid ** 2) / (n - 2))
        x_mean = np.mean(xv)
        sxx = np.sum((xv - x_mean) ** 2)
        if sxx > 0:
            t_crit = stats.t.ppf(0.975, df=n - 2)
            ci = t_crit * s_err * np.sqrt(1.0 / n + (xs - x_mean) ** 2 / sxx)
            ax.fill_between(xs, ys - ci, ys + ci, color=color, alpha=0.14, lw=0)

    r_val = float(stats.pearsonr(xv, yv)[0]) if float(np.std(yv)) > 1e-6 else np.nan
    mae = float(np.mean(np.abs(yv - xv)))
    return r_val, mae


def fit_multivariable_breslow_cox(unseen_df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Fit full 6-covariate Breslow Cox survival model on unseen SHHS1 adults (vital == 0 is death)."""
    req = ["censdate_days", "cvd_death", "age", "sex", "bmi", "ahi", "has_baseline_cvd", "BAG_adj"]
    if not all(c in unseen_df.columns for c in req):
        return None
    s = unseen_df.dropna(subset=req).copy()
    s = s[s["censdate_days"] > 0].copy()
    if len(s) < 10:
        return None
    event = (s["cvd_death"] == 0).astype(int).to_numpy()
    if int(event.sum()) < 3:
        return None

    time_yr = (s["censdate_days"] / 365.25).to_numpy(dtype=np.float64)
    names = [
        "BAG_adj (+5 yr)",
        "Chron. Age (+5 yr)",
        "Male Sex",
        "BMI (+5 kg/m²)",
        "log2(1 + AHI)",
        "Baseline CVD",
    ]
    X = np.column_stack([
        (s["BAG_adj"] / 5.0).to_numpy(dtype=np.float64),
        ((s["age"] - s["age"].mean()) / 5.0).to_numpy(dtype=np.float64),
        (s["sex"].astype(str).str.lower().isin(["male", "m", "1"])).astype(float).to_numpy(),
        ((s["bmi"] - s["bmi"].mean()) / 5.0).to_numpy(dtype=np.float64),
        np.log2(1.0 + np.maximum(s["ahi"].to_numpy(dtype=np.float64), 0.0)),
        s["has_baseline_cvd"].to_numpy(dtype=np.float64),
    ])

    order = np.argsort(-time_yr)
    t_s, e_s, X_s = time_yr[order], event[order], X[order]
    uniq_t = np.unique(t_s[e_s == 1])[::-1]
    beta = np.zeros(X.shape[1], dtype=np.float64)
    try:
        for _ in range(35):
            eta = np.clip(X_s @ beta, -40.0, 40.0)
            exp_eta = np.exp(eta)
            grad = np.zeros_like(beta)
            hess = np.zeros((len(beta), len(beta)))
            idx = 0
            risk_sum = 0.0
            risk_x = np.zeros_like(beta)
            risk_xx = np.zeros((len(beta), len(beta)))
            for ut in uniq_t:
                while idx < len(t_s) and t_s[idx] >= ut:
                    w = exp_eta[idx]
                    xi = X_s[idx]
                    risk_sum += w
                    risk_x += w * xi
                    risk_xx += w * np.outer(xi, xi)
                    idx += 1
                md = (t_s == ut) & (e_s == 1)
                dk = int(np.sum(md))
                mx = risk_x / risk_sum
                grad -= np.sum(X_s[md], axis=0) - dk * mx
                hess += dk * ((risk_xx / risk_sum) - np.outer(mx, mx))
            step = np.linalg.solve(hess + 1e-6 * np.eye(len(beta)), grad)
            beta -= step
            if np.max(np.abs(step)) < 1e-8:
                break
        cov = np.linalg.inv(hess + 1e-6 * np.eye(len(beta)))
        ses = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        zs = beta / ses
        ps = 2.0 * stats.norm.sf(np.abs(zs))
        return pd.DataFrame({
            "term": names,
            "hr": np.exp(np.clip(beta, -25.0, 25.0)),
            "ci_lo": np.exp(np.clip(beta - 1.96 * ses, -25.0, 25.0)),
            "ci_hi": np.exp(np.clip(beta + 1.96 * ses, -25.0, 25.0)),
            "p": ps,
            "n": len(s),
            "deaths": int(event.sum()),
        })
    except np.linalg.LinAlgError:
        return None


# ============================================================================
# MAIN MANUSCRIPT FIGURES (FIG. 1 TO FIG. 6 — ALL 3-PANEL LAYOUTS)
# ============================================================================
def plot_fig1_normative_calibration(df: pd.DataFrame, out_dir: Path) -> None:
    """Fig. 1: Held-Out SHHS1 Reference Age Estimation, Frozen Residualization, and Error ECDF."""
    te = df[df["split_role"] == "shhs1_healthy_test"].dropna(subset=["age", "pred_brain_age"]).copy()
    if te.empty:
        te = df[df["age"].notna() & df["pred_brain_age"].notna()].copy()
    if te.empty:
        return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.4), constrained_layout=True)

    # Panel a: Predicted vs Chronological Age
    x = te["age"].to_numpy()
    y = te["pred_brain_age"].to_numpy()
    lo = min(float(x.min()), float(y.min())) - 2.0
    hi = max(float(x.max()), float(y.max())) + 2.0
    ax1.plot([lo, hi], [lo, hi], ls="--", lw=1.2, color="#7F8C8D", label="Identity (y = x)")
    ax1.scatter(x, y, s=18, alpha=0.58, color=PALETTE["blue"], edgecolors="none", label=f"Reference Test (n={len(te):,})")
    r_val, mae = add_ols_trend(ax1, x, y, color=PALETTE["navy"], label="OLS fit (95% CI)")
    med_ae = float(np.median(np.abs(y - x)))
    ax1.text(
        0.04, 0.95,
        f"n = {len(te):,} lower-risk adults\nMAE = {mae:.2f} yr (Med {med_ae:.2f})\nPearson r = {r_val:.3f}",
        transform=ax1.transAxes, va="top", ha="left", fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#CBD5E1"},
    )
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_xlabel("Chronological Age (years)")
    ax1.set_ylabel("Predicted Sleep EEG Brain Age (years)")
    ax1.set_title("a  Single-Lead Normative Age Estimation", loc="left")
    ax1.grid(True, linestyle="--", alpha=0.25)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6)

    # Panel b: Raw vs Validation-Frozen Residualized BAG
    ax2.axhline(0.0, ls="--", lw=1.1, color="#7F8C8D")
    bag_raw = te["BAG_raw"].to_numpy()
    bag_adj = te["BAG_adj"].to_numpy()
    ax2.scatter(x, bag_raw, s=14, alpha=0.35, color=PALETTE["vermilion"], edgecolors="none", label=r"Raw $\mathrm{BAG}_{\mathrm{raw}}$")
    ax2.scatter(x, bag_adj, s=16, alpha=0.60, color=PALETTE["teal"], edgecolors="none", label=r"Validation-adjusted $\mathrm{BAG}_{\mathrm{adj}}$")
    r_raw, _ = add_ols_trend(ax2, x, bag_raw, color=PALETTE["vermilion"])
    r_adj, _ = add_ols_trend(ax2, x, bag_adj, color=PALETTE["teal"])
    p_adj = stats.pearsonr(x, bag_adj).pvalue if (len(x) > 3 and np.unique(x).size > 1 and np.std(bag_adj) > 1e-6) else np.nan
    ax2.text(
        0.04, 0.95,
        f"Raw r = {r_raw:+.3f}\nAdjusted r = {r_adj:+.3f} ({format_pval(p_adj)})",
        transform=ax2.transAxes, va="top", ha="left", fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#CBD5E1"},
    )
    ax2.set_xlabel("Chronological Age (years)")
    ax2.set_ylabel("Brain Age Gap (years)")
    ax2.set_title("b  Validation-Frozen Linear Residualization", loc="left")
    ax2.grid(True, linestyle="--", alpha=0.25)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6)

    # Panel c: Empirical Cumulative Absolute Error Distribution vs 40-Feature GBDT
    err_tr = np.sort(np.abs(y - x))
    ecdf_y = np.arange(1, len(err_tr) + 1) / len(err_tr)
    ax3.step(err_tr, ecdf_y, where="post", lw=2.0, color=PALETTE["navy"], label=f"Primary Transformer (MAE {mae:.2f} yr)")
    if "pred_brain_age_gbdt" in te.columns and te["pred_brain_age_gbdt"].notna().any():
        yg = te["pred_brain_age_gbdt"].to_numpy()
        err_gb = np.sort(np.abs(yg - x))
        mae_gb = float(np.mean(err_gb))
        ax3.step(err_gb, np.arange(1, len(err_gb) + 1) / len(err_gb), where="post", ls="--", lw=1.8, color=PALETTE["vermilion"], label=f"40-Feature GBDT (MAE {mae_gb:.2f} yr)")
        d_mae = mae - mae_gb
        p_t = stats.ttest_rel(np.abs(y - x), np.abs(yg - x)).pvalue if len(x) > 2 else np.nan
        ax3.text(
            0.36, 0.28,
            f"ΔMAE = {d_mae:+.3f} yr\nPaired t {format_pval(p_t)}",
            transform=ax3.transAxes, va="top", ha="left", fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#CBD5E1"},
        )
    ax3.set_xlabel("Absolute Prediction Error |Pred - Chron| (years)")
    ax3.set_ylabel("Empirical Cumulative Proportion")
    ax3.set_title("c  Cumulative Error vs 40-Feature GBDT", loc="left")
    ax3.grid(True, linestyle="--", alpha=0.25)
    ax3.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6)

    save_dual_format(fig, out_dir, "Fig1_Normative_Calibration_and_Bias_Correction")


def plot_fig2_osa_longitudinal_mortality(df: pd.DataFrame, paired_shhs: pd.DataFrame, res_dir: Path, out_dir: Path) -> None:
    """Fig. 2: Unseen SHHS1 AHI Strata, 5.2-Year Paired Rank Consistency, and Multivariable Cox Forest Plot."""
    unseen = df[
        (df["cohort"] == "SHHS")
        & (df["visit"] == "shhs1")
        & (~df["split_role"].isin(["shhs1_healthy_train", "shhs1_healthy_val"]))
        & df["BAG_adj"].notna()
    ].copy()
    if unseen.empty:
        return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.5))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.16, top=0.89, wspace=0.34)

    # Panel a: Right-open AHI strata [0,5), [5,15), [15,30), >=30
    osa_sub = unseen.dropna(subset=["ahi"]).copy()
    if not osa_sub.empty:
        osa_sub["ahi_bin"] = pd.cut(
            osa_sub["ahi"],
            bins=[0.0, 5.0, 15.0, 30.0, 500.0],
            right=False,
            labels=["Normal\n[0, 5)", "Mild\n[5, 15)", "Moderate\n[15, 30)", "Severe\n≥30"],
        )
        cats = [c for c in osa_sub["ahi_bin"].cat.categories if (osa_sub["ahi_bin"] == c).sum() > 0]
        groups = [osa_sub.loc[osa_sub["ahi_bin"] == c, "BAG_adj"].to_numpy() for c in cats]
        tick_lbls = [f"{c}\n(n={len(g):,})" for c, g in zip(cats, groups)]
        ax1.axhline(0.0, ls="--", lw=1.0, color="#7F8C8D")
        bp = ax1.boxplot(groups, tick_labels=tick_lbls, patch_artist=True, widths=0.48, showfliers=False, medianprops={"color": "#1C2833", "lw": 1.6})
        cols_a = [PALETTE["sky"], PALETTE["blue"], PALETTE["amber"], PALETTE["crimson"]][: len(groups)]
        for pos, (patch, col, g) in enumerate(zip(bp["boxes"], cols_a, groups), start=1):
            patch.set_facecolor(col)
            patch.set_alpha(0.45)
            m_g = float(np.mean(g))
            sem_g = float(stats.sem(g)) if len(g) > 1 else 0.0
            ax1.errorbar([pos], [m_g], yerr=[sem_g], fmt="o", color="#1C2833", markersize=4.8, capsize=3, zorder=5)
            ax1.text(pos, m_g + sem_g + 0.55, f"{m_g:+.2f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
        if len(groups) >= 2 and all(len(g) >= 2 for g in groups):
            kw_h, kw_p = stats.kruskal(*groups)
            ax1.text(
                0.04, 0.95, f"Kruskal-Wallis H = {kw_h:.1f}\n{format_pval(kw_p)}",
                transform=ax1.transAxes, va="top", ha="left", fontsize=8.1,
                bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#CBD5E1"},
            )
    ax1.set_xlabel("Baseline AHI (nsrr_ahi_hp3u, events/h)")
    ax1.set_ylabel(r"Adjusted Brain Age Gap, $\mathrm{BAG}_{\mathrm{adj}}$ (years)")
    ax1.set_title("a  Sleep Apnea Severity Association", loc="left")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.25)

    # Panel b: Strictly unseen 5.20-yr longitudinal rank consistency
    if not paired_shhs.empty and {"BAG_adj_v1", "BAG_adj_v2"}.issubset(paired_shhs.columns):
        p_sub = paired_shhs.copy()
        if "split_role_v1" in p_sub.columns:
            unseen_p = p_sub[~p_sub["split_role_v1"].isin(["shhs1_healthy_train", "shhs1_healthy_val"])].dropna(subset=["BAG_adj_v1", "BAG_adj_v2"])
            if len(unseen_p) >= 3:
                p_sub = unseen_p
        p_sub = p_sub.dropna(subset=["BAG_adj_v1", "BAG_adj_v2"])
        if len(p_sub) >= 3:
            v1 = p_sub["BAG_adj_v1"].to_numpy()
            v2 = p_sub["BAG_adj_v2"].to_numpy()
            lo = min(float(v1.min()), float(v2.min())) - 1.5
            hi = max(float(v1.max()), float(v2.max())) + 1.5
            ax2.plot([lo, hi], [lo, hi], ls="--", lw=1.1, color="#7F8C8D")
            ax2.scatter(v1, v2, s=14, alpha=0.42, color=PALETTE["teal"], edgecolors="none")
            r_l, _ = add_ols_trend(ax2, v1, v2, color=PALETTE["navy"])
            p_l = stats.pearsonr(v1, v2).pvalue if (len(v1) > 3 and np.std(v1) > 1e-6 and np.std(v2) > 1e-6) else np.nan
            ax2.text(
                0.04, 0.95, f"Unseen pairs n = {len(p_sub):,}\nRank r = {r_l:.3f} ({format_pval(p_l)})",
                transform=ax2.transAxes, va="top", ha="left", fontsize=8.1,
                bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#CBD5E1"},
            )
            ax2.set_xlim(lo, hi)
            ax2.set_ylim(lo, hi)
    ax2.set_xlabel(r"Visit 1 $\mathrm{BAG}_{\mathrm{adj}}$ (125 Hz, years)")
    ax2.set_ylabel(r"Visit 2 $\mathrm{BAG}_{\mathrm{adj}}$ (+5.20 yr, 128 Hz, years)")
    ax2.set_title("b  Five-Year Rank-Order Consistency", loc="left")
    ax2.grid(True, linestyle="--", alpha=0.25)

    # Panel c: Multivariable Breslow Cox Forest Plot + Harrell's C annotation
    cox_tbl = fit_multivariable_breslow_cox(unseen)
    if cox_tbl is not None:
        y_idx = np.arange(len(cox_tbl))
        ax3.axvline(1.0, ls="--", lw=1.1, color="#7F8C8D")
        for i, row in cox_tbl.iterrows():
            col = PALETTE["crimson"] if i == 0 else PALETTE["navy"]
            hr_plot = min(float(row["hr"]), 4.2)
            lo_plot = max(float(row["ci_lo"]), 0.56)
            hi_plot = min(float(row["ci_hi"]), 4.4)
            ax3.errorbar(
                hr_plot, i, xerr=[[max(0.0, hr_plot - lo_plot)], [max(0.0, hi_plot - hr_plot)]],
                fmt="o", color=col, markersize=5.5, lw=1.7, capsize=3.5,
            )
            ax3.text(
                min(float(row["ci_hi"]), 4.4) + 0.04, i, f"{row['hr']:.3f} ({format_pval(row['p'])})",
                va="center", ha="left", fontsize=7.6, color=col, fontweight="bold" if i == 0 else "normal",
            )
        cox_csv = res_dir / "ed_table3d_cox_mortality_models.csv"
        if cox_csv.exists():
            cdf = pd.read_csv(cox_csv)
            c_b = cdf[cdf["model_spec"] == "Base_Clinical_Without_BAG"]["harrell_c"]
            c_f = cdf[cdf["model_spec"] == "Primary_Full_Multivariable"]["harrell_c"]
            if not c_b.empty and not c_f.empty:
                ax3.text(
                    0.97, 0.34,
                    f"n = {int(cox_tbl['n'].iloc[0]):,} | {int(cox_tbl['deaths'].iloc[0]):,} deaths\nHarrell C: {float(c_b.iloc[0]):.4f} → {float(c_f.iloc[0]):.4f}",
                    transform=ax3.transAxes, va="center", ha="right", fontsize=7.6,
                    bbox={"boxstyle": "round,pad=0.30", "facecolor": "white", "edgecolor": "#CBD5E1"},
                )
        ax3.set_yticks(y_idx)
        ax3.set_yticklabels(cox_tbl["term"].tolist())
        ax3.invert_yaxis()
        hi_cap = min(float(cox_tbl["ci_hi"].max()), 4.5)
        ax3.set_xlim(0.55, hi_cap + 0.85)
        ax3.set_xlabel("Adjusted Hazard Ratio (95% CI)")
        ax3.set_title("c  All-Cause Mortality Cox Hazard", loc="left")
        ax3.grid(True, axis="x", linestyle="--", alpha=0.25)

    save_dual_format(fig, out_dir, "Fig2_OSA_Gradient_Longitudinal_and_Cox_Mortality")


def plot_fig3_mesa_multiethnic(df: pd.DataFrame, res_dir: Path, out_dir: Path) -> None:
    """Fig. 3: Zero-Shot MESA Exam 5 Subset Accuracy, Subgroup MAE, and Subgroup BAG Distribution."""
    mesa = df[(df["cohort"] == "MESA") & df["age"].notna() & df["pred_brain_age"].notna()].copy()
    if mesa.empty:
        return

    mesa["race_clean"] = mesa["race"].apply(format_mesa_race)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.4), constrained_layout=True)

    # Panel a: Scatter
    x_all = mesa["age"].to_numpy()
    y_all = mesa["pred_brain_age"].to_numpy()
    lo = min(float(x_all.min()), float(y_all.min())) - 2.0
    hi = max(float(x_all.max()), float(y_all.max())) + 2.0
    ax1.plot([lo, hi], [lo, hi], ls="--", lw=1.2, color="#7F8C8D")

    for r_name in ["White", "Hispanic", "Black", "Chinese-American", "Other/Multiple"]:
        sub = mesa[mesa["race_clean"] == r_name]
        if sub.empty:
            continue
        ax1.scatter(
            sub["age"], sub["pred_brain_age"], s=22, alpha=0.74,
            color=RACE_COLORS.get(r_name, PALETTE["slate"]),
            label=f"{r_name} (n={len(sub):,})",
        )

    r_val, mae = add_ols_trend(ax1, x_all, y_all, color="#1C2833")
    ax1.text(
        0.04, 0.95, f"MESA subset (n={len(mesa):,}, 256 Hz)\nMAE = {mae:.2f} yr | r = {r_val:.3f}",
        transform=ax1.transAxes, va="top", ha="left", fontsize=8.1,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#CBD5E1"},
    )
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_xlabel("Chronological Age (years)")
    ax1.set_ylabel("Zero-Shot Predicted Brain Age (years)")
    ax1.set_title("a  Zero-Shot Transfer to MESA (256 Hz)", loc="left")
    ax1.grid(True, linestyle="--", alpha=0.25)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.5)

    order = [r for r in ["White", "Hispanic", "Black", "Chinese-American", "Other/Multiple"] if r in set(mesa["race_clean"])]
    data_list = [mesa.loc[mesa["race_clean"] == r, "BAG_adj"].to_numpy() for r in order]
    short_r = {"Chinese-American": "Chinese-Am."}
    tick_lbls = [f"{short_r.get(r, r)}\n(n={len(v):,})" for r, v in zip(order, data_list)]

    # Panel b: Subgroup MAE comparison
    x_pos = np.arange(len(order))
    tr_maes = [float(np.mean(np.abs(mesa.loc[mesa["race_clean"] == r, "pred_brain_age"] - mesa.loc[mesa["race_clean"] == r, "age"]))) for r in order]
    gb_col = "pred_brain_age_gbdt" if "pred_brain_age_gbdt" in mesa.columns else None
    if gb_col and mesa[gb_col].notna().any():
        gb_maes = [float(np.mean(np.abs(mesa.loc[mesa["race_clean"] == r, gb_col] - mesa.loc[mesa["race_clean"] == r, "age"]))) for r in order]
        w = 0.35
        b1 = ax2.bar(x_pos - w / 2, tr_maes, width=w, color=PALETTE["navy"], label="Primary Transformer")
        b2 = ax2.bar(x_pos + w / 2, gb_maes, width=w, color="#94A3B8", label="40-Feature GBDT")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if np.isfinite(h):
                    ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=7.4)
        ax2.set_ylim(0, max(max(tr_maes), max(gb_maes)) * 1.24)
        ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.5)
    else:
        b1 = ax2.bar(x_pos, tr_maes, width=0.48, color=PALETTE["navy"])
        for bar in b1:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6)
        ax2.set_ylim(0, max(tr_maes) * 1.24)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(tick_lbls, fontsize=7.8)
    ax2.set_ylabel("Mean Absolute Error (years)")
    ax2.set_title("b  Subgroup Prediction Error", loc="left")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.25)

    # Panel c: Subgroup BAG_adj distribution
    ax3.axhline(0.0, ls="--", lw=1.1, color="#7F8C8D")
    bp = ax3.boxplot(
        data_list, tick_labels=tick_lbls, patch_artist=True, widths=0.46,
        showfliers=False, medianprops={"color": "#1C2833", "lw": 1.6},
    )
    rng = np.random.default_rng(42)
    for pos, (patch, r_name, vals) in enumerate(zip(bp["boxes"], order, data_list), start=1):
        col = RACE_COLORS.get(r_name, PALETTE["slate"])
        patch.set_facecolor(col)
        patch.set_alpha(0.45)
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax3.scatter(np.full(len(vals), pos) + jitter, vals, s=15, alpha=0.58, color=col, edgecolors="none")

    kw_p, anc_p, res_r = np.nan, np.nan, np.nan
    m_csv = res_dir / "mesa_multiethnic_stratification.csv"
    if m_csv.exists():
        mdf = pd.read_csv(m_csv)
        if not mdf.empty and {"kruskal_wallis_p", "ancova_p", "residual_age_r"}.issubset(mdf.columns):
            kw_p = float(mdf["kruskal_wallis_p"].iloc[0])
            anc_p = float(mdf["ancova_p"].iloc[0])
            res_r = float(mdf["residual_age_r"].iloc[0])
    if not np.isfinite(kw_p) and len(data_list) >= 2 and all(len(v) >= 2 for v in data_list):
        kw_p = float(stats.kruskal(*data_list).pvalue)
    if not np.isfinite(res_r) and len(mesa) >= 4 and mesa["age"].nunique() > 1 and mesa["BAG_adj"].std() > 1e-6:
        res_r = float(stats.pearsonr(mesa["age"], mesa["BAG_adj"])[0])
    stat_lines = []
    if np.isfinite(kw_p):
        stat_lines.append(f"Kruskal-Wallis {format_pval(kw_p)}")
    if np.isfinite(anc_p):
        stat_lines.append(f"Conditional ANCOVA {format_pval(anc_p)}")
    if np.isfinite(res_r):
        stat_lines.append(f"Residual Age r = {res_r:+.3f}")
    if stat_lines:
        ax3.text(
            0.04, 0.95, "\n".join(stat_lines),
            transform=ax3.transAxes, va="top", ha="left", fontsize=7.7,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#CBD5E1"},
        )
    ymin_c = min(float(mesa["BAG_adj"].min()) - 2.0, -18.0)
    ymax_c = max(float(mesa["BAG_adj"].max()) + 6.0, 20.0)
    ax3.set_ylim(ymin_c, ymax_c)
    ax3.set_ylabel(r"Adjusted Brain Age Gap, $\mathrm{BAG}_{\mathrm{adj}}$ (years)")
    ax3.set_title("c  Subgroup BAG Distribution", loc="left")
    ax3.grid(True, axis="y", linestyle="--", alpha=0.25)

    save_dual_format(fig, out_dir, "Fig3_MESA_MultiEthnic_External_Validation")


def plot_fig4_abc_intervention(paired_abc: pd.DataFrame, out_dir: Path) -> None:
    """Fig. 4: Complete-Case Randomized ABC Trial Assigned-Arm Trajectories & Exploratory Associations."""
    if paired_abc.empty:
        return
    valid = paired_abc.dropna(subset=["BAG_adj_base", "BAG_adj_m09"]).copy()
    if valid.empty:
        return
    valid["arm_label"] = valid["treatment_arm_base"].apply(format_abc_arm)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.6), constrained_layout=True)
    arm_colors = {"Assigned Gastric Banding": PALETTE["teal"], "Assigned CPAP (Off-Mask)": PALETTE["blue"]}

    # Panel a: Paired baseline -> Month 9 by assigned arm
    arms = sorted(valid["arm_label"].unique())
    ax1.axhline(0.0, ls="--", lw=1.0, color="#7F8C8D")
    x_centers = np.arange(len(arms)) * 1.6
    y_max = float(max(valid["BAG_adj_base"].max(), valid["BAG_adj_m09"].max()))
    y_min = float(min(valid["BAG_adj_base"].min(), valid["BAG_adj_m09"].min()))
    y_span = max(1.0, y_max - y_min)

    for idx, arm_name in enumerate(arms):
        grp = valid[valid["arm_label"] == arm_name]
        x0, x1 = x_centers[idx] - 0.28, x_centers[idx] + 0.28
        col = arm_colors.get(arm_name, PALETTE["purple"])
        for _, r in grp.iterrows():
            ax1.plot([x0, x1], [r["BAG_adj_base"], r["BAG_adj_m09"]], color=col, alpha=0.28, lw=1.0)
            ax1.scatter([x0, x1], [r["BAG_adj_base"], r["BAG_adj_m09"]], color=col, alpha=0.50, s=16)
        m0, m1 = float(grp["BAG_adj_base"].mean()), float(grp["BAG_adj_m09"].mean())
        s0 = float(stats.sem(grp["BAG_adj_base"])) if len(grp) > 1 else 0.0
        s1 = float(stats.sem(grp["BAG_adj_m09"])) if len(grp) > 1 else 0.0
        ax1.errorbar([x0, x1], [m0, m1], yerr=[s0, s1], fmt="-o", color="#1C2833", lw=2.2, markersize=5.5, capsize=4, zorder=5)
        d_mean = float((grp["BAG_adj_m09"] - grp["BAG_adj_base"]).mean())
        ax1.text(
            x_centers[idx], float(max(grp["BAG_adj_base"].max(), grp["BAG_adj_m09"].max())) + 0.05 * y_span,
            f"Mean Δ = {d_mean:+.2f} yr", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=col,
        )

    if len(arms) == 2:
        g0 = valid[valid["arm_label"] == arms[0]]["delta_BAG_adj"].dropna()
        g1 = valid[valid["arm_label"] == arms[1]]["delta_BAG_adj"].dropna()
        if len(g0) >= 2 and len(g1) >= 2:
            wp = float(stats.ttest_ind(g0, g1, equal_var=False).pvalue)
            ax1.text(0.04, 0.96, f"Between-arm Welch {format_pval(wp)}", transform=ax1.transAxes, va="top", ha="left", fontsize=7.8)

    tick_pos, tick_names = [], []
    for idx, arm_name in enumerate(arms):
        n_g = int((valid["arm_label"] == arm_name).sum())
        short = "Assigned LGB" if "Gastric" in arm_name else "Assigned CPAP"
        tick_pos.extend([x_centers[idx] - 0.28, x_centers[idx] + 0.28])
        tick_names.extend([f"Baseline\n{short}\n(n={n_g})", "Month 9\nOff-CPAP"])
    ax1.set_xticks(tick_pos)
    ax1.set_xticklabels(tick_names, fontsize=7.9)
    ax1.set_ylim(y_min - 0.10 * y_span, y_max + 0.26 * y_span)
    ax1.set_ylabel(r"Off-CPAP $\mathrm{BAG}_{\mathrm{adj}}$ (years)")
    ax1.set_title("a  Nine-Month Assigned-Arm Trajectories", loc="left")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.25)

    # Panel b & c: dBAG_adj vs dBMI and dAHI (with LOO sensitivity on dAHI)
    for ax_m, col_x, x_lbl, title_m in [
        (ax2, "delta_BMI", r"Nine-Month $\Delta\mathrm{BMI}$ (kg/m²)", r"b  Association with Weight Change ($\Delta\mathrm{BMI}$)"),
        (ax3, "delta_AHI", r"Nine-Month Off-CPAP $\Delta\mathrm{AHI}$ (events/h)", r"c  Association with Apnea Change ($\Delta\mathrm{AHI}$)"),
    ]:
        ax_m.axhline(0.0, ls="--", lw=1.0, color="#7F8C8D")
        ax_m.axvline(0.0, ls=":", lw=1.0, color="#7F8C8D")
        for arm_name, grp in valid.groupby("arm_label"):
            sub = grp.dropna(subset=[col_x, "delta_BAG_adj"])
            if not sub.empty:
                ax_m.scatter(
                    sub[col_x], sub["delta_BAG_adj"], s=30, alpha=0.80,
                    color=arm_colors.get(arm_name, PALETTE["purple"]),
                    label=f"{arm_name} (n={len(sub)})",
                )
        sub_all = valid.dropna(subset=[col_x, "delta_BAG_adj"])
        if len(sub_all) >= 4 and sub_all[col_x].nunique() > 1:
            r_p, _ = add_ols_trend(ax_m, sub_all[col_x].to_numpy(), sub_all["delta_BAG_adj"].to_numpy(), color="#1C2833")
            rho, p_rho = stats.spearmanr(sub_all[col_x], sub_all["delta_BAG_adj"])
            p_p = stats.pearsonr(sub_all[col_x], sub_all["delta_BAG_adj"]).pvalue
            txt = f"Spearman ρ = {rho:+.3f} ({format_pval(p_rho)})\nPearson r = {r_p:+.3f} ({format_pval(p_p)})"
            if col_x == "delta_AHI" and len(sub_all) >= 6:
                sub_loo = sub_all.drop(index=sub_all["delta_AHI"].idxmin())
                if sub_loo["delta_AHI"].nunique() > 1 and sub_loo["delta_BAG_adj"].std() > 1e-6:
                    r_loo, p_loo = stats.pearsonr(sub_loo["delta_AHI"], sub_loo["delta_BAG_adj"])
                    txt += f"\nExcl. extreme (n={len(sub_loo)}): r = {r_loo:+.3f} ({format_pval(p_loo)})"
            ax_m.text(
                0.04, 0.95, txt,
                transform=ax_m.transAxes, va="top", ha="left", fontsize=7.8,
                bbox={"boxstyle": "round,pad=0.30", "facecolor": "white", "edgecolor": "#CBD5E1"},
            )
        ax_m.set_xlabel(x_lbl)
        ax_m.set_ylabel(r"Nine-Month Off-CPAP $\Delta\mathrm{BAG}_{\mathrm{adj}}$ (years)")
        ax_m.set_title(title_m, loc="left")
        ax_m.grid(True, linestyle="--", alpha=0.25)
        ax_m.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.4)

    save_dual_format(fig, out_dir, "Fig4_ABC_RCT_Assigned_Arm_and_Apnea_Associations")


def plot_fig5_salience_pooling(res_dir: Path, out_dir: Path) -> None:
    """Fig. 5: Contrasting Terminal Salience Gate Pooling Regimes Across Stages, Night Progression, and Single Night."""
    stage_csv = res_dir / "salience_by_sleep_stage.csv"
    cycle_csv = res_dir / "salience_by_night_cycle.csv"
    if not stage_csv.exists():
        return

    stage_df = pd.read_csv(stage_csv)
    cycle_df = pd.read_csv(cycle_csv) if cycle_csv.exists() else pd.DataFrame()
    bins_npz = res_dir / "salience_twenty_bins.npz"
    ex_npz = res_dir / "salience_exemplar_night.npz"

    has_exemplar = ex_npz.exists()
    fig = plt.figure(figsize=(13.4, 8.6 if has_exemplar else 4.6))
    if has_exemplar:
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.12], hspace=0.34, wspace=0.24)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
    else:
        gs = fig.add_gridspec(1, 2, wspace=0.24)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])

    # Panel a: Stage SER
    x_pos = np.arange(len(STAGE_ORDER))
    w_bar = 0.20
    series_cfg = [
        ("SHHS1_Healthy_Test", "Full Tri-Modal Transformer", -1.5 * w_bar, "#1F4E78", "SHHS1 Test: Tri-Modal V7"),
        ("SHHS1_Healthy_Test", "Pure C4-M1 Wearable (No XML)", -0.5 * w_bar, "#5B9BD5", "SHHS1 Test: Spectra-Only V1"),
        ("MESA_ZeroShot", "Full Tri-Modal Transformer", 0.5 * w_bar, "#117864", "MESA Zero-Shot: Tri-Modal V7"),
        ("MESA_ZeroShot", "Pure C4-M1 Wearable (No XML)", 1.5 * w_bar, "#48C9B0", "MESA Zero-Shot: Spectra-Only V1"),
    ]
    ax_a.axhline(1.0, color="#B91C1C", linestyle="--", lw=1.2, zorder=1, label="Uniform Baseline (1.0x)")
    alias_map = {
        "Full Tri-Modal Transformer": ["Full Tri-Modal Transformer", "V7_Full_TriModal"],
        "Pure C4-M1 Wearable (No XML)": ["Pure C4-M1 Wearable (No XML)", "V1_SpectraOnly_C4M1"],
    }
    for ctag, mlbl, offset, col, leg in series_cfg:
        sub = stage_df[(stage_df["Cohort"] == ctag) & (stage_df["Model"].isin(alias_map.get(mlbl, [mlbl])))].set_index("Sleep_Stage")
        if sub.empty:
            continue
        means = [sub.loc[s, "SER_Mean"] if s in sub.index else 0.0 for s in STAGE_ORDER]
        if "SER_SEM" in sub.columns:
            ci95 = [1.96 * sub.loc[s, "SER_SEM"] if (s in sub.index and pd.notna(sub.loc[s, "SER_SEM"])) else 0.0 for s in STAGE_ORDER]
        else:
            ci95 = [0.0 for _ in STAGE_ORDER]
        ax_a.bar(x_pos + offset, means, width=w_bar, color=col, yerr=ci95, capsize=2.2, error_kw={"lw": 0.9}, zorder=3, label=leg)

    _, f5_ymax = ax_a.get_ylim()
    ax_a.set_ylim(0, max(2.4, f5_ymax * 1.24))
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(STAGE_ORDER, fontweight="bold")
    ax_a.set_ylabel("Salience Enrichment Ratio (SER ± 95% CI)")
    ax_a.set_title("a  Stage-Conditional Terminal Pooling (V1 vs V7)", loc="left")
    ax_a.grid(True, axis="y", linestyle="--", alpha=0.30)
    ax_a.legend(fontsize=7.3, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right")

    # Panel b: 20-Bin Overnight Progression
    ax_b.axhline(1.0, color="#7F8C8D", linestyle="--", lw=1.1)
    if bins_npz.exists():
        bdata = np.load(bins_npz)
        pct_x = np.linspace(2.5, 97.5, 20)
        ages_te = bdata["ages_te"]
        b_full = bdata["bins20_test_full"]
        b_wear = bdata["bins20_test_wear"]
        b_osa = bdata["bins20_osa_full"]

        def _ribbon(mat: np.ndarray, color: str, ls: str, label: str) -> None:
            valid_rows = mat[~np.all(np.isnan(mat), axis=1)]
            if len(valid_rows) < 2:
                return
            m = np.nanmean(valid_rows, axis=0)
            denom = np.maximum(1, np.sum(np.isfinite(valid_rows), axis=0))
            sem = np.nanstd(valid_rows, axis=0, ddof=1) / np.sqrt(denom) if len(valid_rows) > 2 else np.zeros_like(m)
            ax_b.plot(pct_x, m, color=color, linestyle=ls, lw=2.0, label=f"{label} (n={len(valid_rows)})")
            ax_b.fill_between(pct_x, m - 1.96 * sem, m + 1.96 * sem, color=color, alpha=0.14)

        mid_m = ages_te < 60.0
        old_m = ages_te >= 70.0
        if mid_m.sum() >= 5 and old_m.sum() >= 5:
            _ribbon(b_full[mid_m], "#1F4E78", "-", "Reference <60 yr (V7)")
            _ribbon(b_full[old_m], "#2E86C1", "--", "Reference ≥70 yr (V7)")
        else:
            _ribbon(b_full, "#1F4E78", "-", "SHHS1 Test (Tri-Modal V7)")
        _ribbon(b_wear, "#117864", "-.", "SHHS1 Test (Spectra-Only V1)")
        if len(b_osa) >= 3:
            _ribbon(b_osa, "#B91C1C", "-", "Unseen Severe OSA (AHI ≥30, V7)")
        ax_b.set_xlim(0, 100)
        ax_b.set_xlabel("Normalized Progression Across Recording Window (% of Night, Q1 → Q4)")
    elif not cycle_df.empty:
        q_sub = cycle_df[(cycle_df["Cohort"] == "SHHS1_Healthy_Test") & (cycle_df["Segment_Type"] == "Ultradian_Quartile")]
        qx = np.arange(1, 5)
        for mlbl, col in [("Full Tri-Modal Transformer", "#1F4E78"), ("Pure C4-M1 Wearable (No XML)", "#117864")]:
            s = q_sub[q_sub["Model"] == mlbl]
            if len(s) == 4:
                ax_b.errorbar(qx, s["SER_Mean"], yerr=1.96 * s["SER_SEM"].fillna(0.0), fmt="-o", color=col, lw=2.0, capsize=3.5, label=mlbl)
        ax_b.set_xticks(qx)
        ax_b.set_xticklabels(["Q1 (0-25%)", "Q2 (25-50%)", "Q3 (50-75%)", "Q4 (75-100%)"])
        ax_b.set_xlabel("Recording Quartile")

    ax_b.set_ylabel("Salience Enrichment Ratio (SER)")
    ax_b.set_title("b  Overnight Pooling Trajectories Across the Night", loc="left")
    ax_b.grid(True, linestyle="--", alpha=0.30)
    ax_b.legend(fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="best")

    if has_exemplar:
        ex = np.load(ex_npz)
        gs_c = gs[1, :].subgridspec(3, 1, height_ratios=[0.65, 1.15, 0.95], hspace=0.14)
        ax_c1 = fig.add_subplot(gs_c[0])
        ax_c2 = fig.add_subplot(gs_c[1], sharex=ax_c1)
        ax_c3 = fig.add_subplot(gs_c[2], sharex=ax_c1)

        stgs = ex["stages"]
        t_hr = np.arange(len(stgs)) * 0.5 / 60.0
        hyp_map = {3: 0, 2: 1, 1: 2, 4: 3, 0: 4, 5: 4}
        hyp_y = np.array([hyp_map.get(int(s), 4) for s in stgs])
        ax_c1.step(t_hr, hyp_y, where="post", color="#102A43", lw=1.3)
        ax_c1.set_yticks([0, 1, 2, 3, 4])
        ax_c1.set_yticklabels(["N3", "N2", "N1", "REM", "Wake"], fontsize=8.0)
        ax_c1.set_title(
            f"c  Illustrative Unseen Test Night (Chron. Age {float(ex['age'][0]):.0f} yr | "
            f"Tri-Modal V7 Pred {float(ex['pred_full'][0]):.1f} yr | Spectra-Only V1 Pred {float(ex['pred_wear'][0]):.1f} yr)",
            loc="left",
        )
        plt.setp(ax_c1.get_xticklabels(), visible=False)

        freqs = np.linspace(0.5, 32.0, 64)
        psd_mat = ex["log_psd"].T
        vmin, vmax = np.percentile(psd_mat, [5, 97])
        ax_c2.imshow(psd_mat, aspect="auto", origin="lower", extent=[0.0, max(t_hr[-1], 0.1), freqs[0], freqs[-1]], vmin=vmin, vmax=vmax, cmap="magma")
        ax_c2.set_ylabel("C4-M1 (Hz)", fontsize=8.5)
        ax_c2.set_yticks([1, 4, 12, 16, 28])
        plt.setp(ax_c2.get_xticklabels(), visible=False)

        kern = np.ones(7) / 7.0
        sf_sm = np.convolve(ex["ser_full"], kern, mode="same")
        sw_sm = np.convolve(ex["ser_wear"], kern, mode="same")
        ax_c3.axhline(1.0, color="#7F8C8D", linestyle="--", lw=1.0)
        ax_c3.plot(t_hr, sf_sm, color="#1F4E78", lw=1.6, label="Tri-Modal V7 SER(t)")
        ax_c3.plot(t_hr, sw_sm, color="#117864", lw=1.5, alpha=0.88, label="Spectra-Only V1 SER(t)")
        ax_c3.set_xlim(0.0, max(t_hr[-1], 0.1))
        ax_c3.set_ylim(0.0, max(float(np.max(sf_sm)), float(np.max(sw_sm)), 2.0) * 1.14)
        ax_c3.set_xlabel("Elapsed Time Across Recording Window (hours)")
        ax_c3.set_ylabel("Salience SER", fontsize=8.5)
        ax_c3.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2)

    save_dual_format(fig, out_dir, "Fig5_Salience_Gate_Pooling_Regimes")


def plot_fig6_ablation_and_agreement(res_dir: Path, out_dir: Path) -> None:
    """Fig. 6: Controlled V0-V7 Ablation MAE, Individual-Level V1-vs-V7 Bland-Altman Scatter, and Longitudinal/Survival."""
    m_csv = res_dir / "ablation_study_metrics.csv"
    t_csv = res_dir / "ablation_test_predictions.csv"
    if not (m_csv.exists() and t_csv.exists()):
        return

    df_m = pd.read_csv(m_csv)
    df_test = pd.read_csv(t_csv)

    short_name_map: Dict[str, str] = {
        "0_tabular_gbdt_40feat": "V0: 40-Feature GBDT",
        "1_pure_c4m1_wearable": "V1: Spectra-Only C4-M1",
        "2_bimodal_spec_stage": "V2: Spectra + 5 Stages",
        "3_no_local_conv1d": "V3: w/o 2.5-min Conv1D",
        "4_no_positional_enc": "V4: w/o Positional Enc.",
        "5_no_self_attention": "V5: w/o Self-Attention",
        "6_masked_mean_pooling": "V6: Uniform Mean Pool",
        "7_full_trimodal_salience": "V7: Full Tri-Modal",
    }

    fig = plt.figure(figsize=(15.6, 5.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.0, 1.18], wspace=0.31)

    # Panel a: Horizontal bar comparison across V0..V7
    ax1 = fig.add_subplot(gs[0, 0])
    labels_a = [short_name_map.get(k, k) for k in df_m["Variant_Key"]]
    y = np.arange(len(labels_a))
    h = 0.35
    shhs_mae = df_m["SHHS1_Test_MAE"].to_numpy(dtype=np.float64)
    mesa_mae = df_m["MESA_ZeroShot_MAE"].to_numpy(dtype=np.float64)

    bars1 = ax1.barh(y - h / 2, shhs_mae, height=h, color=PALETTE["navy"], label=f"SHHS1 Test (n={len(df_test):,})")
    bars2 = ax1.barh(y + h / 2, np.nan_to_num(mesa_mae, nan=0.0), height=h, color=PALETTE["mint"], label="MESA Subset")
    for b, val in zip(bars1, shhs_mae):
        if np.isfinite(val):
            ax1.text(val + 0.10, b.get_y() + b.get_height() / 2, f"{val:.2f}", va="center", ha="left", fontsize=8.0, color="#12324F", fontweight="semibold")
    for b, val in zip(bars2, mesa_mae):
        if np.isfinite(val):
            ax1.text(val + 0.10, b.get_y() + b.get_height() / 2, f"{val:.2f}", va="center", ha="left", fontsize=8.0, color="#195C4D", fontweight="semibold")

    max_mae = float(np.nanmax(np.concatenate([shhs_mae, np.nan_to_num(mesa_mae, nan=0.0)]))) if len(shhs_mae) else 8.0
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_a)
    ax1.set_ylim(len(labels_a) - 0.35, -1.35)
    ax1.set_xlim(0, max_mae * 1.25)
    ax1.set_xlabel("Mean Absolute Error (years)")
    ax1.set_title("a  Controlled Ablation Suite (V0–V7)", loc="left", pad=8)
    ax1.grid(axis="x", linestyle="--", alpha=0.32)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", columnspacing=0.9)

    # Panel b: Individual-Level V1 vs V7 Agreement + Bland-Altman 95% LoA
    ax2 = fig.add_subplot(gs[0, 1])
    full_cols = [c for c in df_test.columns if "7_full" in c]
    wear_cols = [c for c in df_test.columns if "1_pure" in c]
    if full_cols and wear_cols:
        xf = df_test[full_cols[0]].to_numpy(dtype=np.float64)
        yw = df_test[wear_cols[0]].to_numpy(dtype=np.float64)
        r_te = float(np.corrcoef(xf, yw)[0, 1]) if (len(xf) > 2 and np.std(xf) > 1e-6 and np.std(yw) > 1e-6) else np.nan
        diff_17 = yw - xf
        mad_17 = float(np.mean(np.abs(diff_17)))
        bias_17 = float(np.mean(diff_17))
        sd_17 = float(np.std(diff_17, ddof=1)) if len(diff_17) > 1 else 0.0
        loa_lo, loa_hi = bias_17 - 1.96 * sd_17, bias_17 + 1.96 * sd_17

        lo = min(float(np.min(xf)), float(np.min(yw))) - 1.5
        hi = max(float(np.max(xf)), float(np.max(yw))) + 1.5
        ax2.scatter(xf, yw, s=18, alpha=0.58, color="#3B6998", edgecolors="none")
        ax2.plot([lo, hi], [lo, hi], linestyle="--", lw=1.5, color="#B91C1C", label="Identity (y = x)")
        ax2.set_xlim(lo, hi)
        ax2.set_ylim(lo, hi)
        ax2.text(
            0.04, 0.95,
            f"r = {r_te:.3f} (n = {len(xf):,})\nMean |V1 - V7| = {mad_17:.2f} yr\nBias = {bias_17:+.2f} yr\n95% LoA: {loa_lo:+.1f} to {loa_hi:+.1f} yr",
            transform=ax2.transAxes, va="top", ha="left", fontsize=7.9,
            bbox={"boxstyle": "round,pad=0.34", "facecolor": "white", "edgecolor": "#CBD5E1"},
        )
        ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax2.set_xlabel("Tri-Modal V7 Brain Age (years)")
    ax2.set_ylabel("Spectra-Only V1 Brain Age (years)")
    ax2.set_title("b  Individual-Level V1 vs V7 Dispersion", loc="left", pad=8)
    ax2.grid(True, linestyle="--", alpha=0.32)

    # Panel c: 5.2-Yr Rank Consistency & Multivariable Cox Excess Hazard
    ax3 = fig.add_subplot(gs[0, 2])
    pref_keys = ["1_pure_c4m1_wearable", "2_bimodal_spec_stage", "6_masked_mean_pooling", "7_full_trimodal_salience"]
    sub_c = df_m[df_m["Variant_Key"].isin(pref_keys)].copy()
    if len(sub_c) < 2:
        sub_c = df_m.copy()
    sub_c = sub_c.reset_index(drop=True)

    xtick_map = {
        "1_pure_c4m1_wearable": "V1: Spectra\nOnly",
        "2_bimodal_spec_stage": "V2: Spec +\n5 Stages",
        "6_masked_mean_pooling": "V6: Uniform\nMean Pool",
        "7_full_trimodal_salience": "V7: Salience\nTri-Modal",
    }
    x_c = np.arange(len(sub_c))
    w3, gap = 0.27, 0.09
    stab = np.nan_to_num(sub_c["SHHS_Unseen_5yr_Stability_r"].to_numpy(dtype=np.float64), nan=0.0)
    hrs = sub_c["SHHS_Mortality_HR_per5yr"].to_numpy(dtype=np.float64)
    pvals = sub_c["SHHS_Mortality_Cox_p"].to_numpy(dtype=np.float64)
    exc_hr = np.maximum(0.0, np.nan_to_num(hrs - 1.0, nan=0.0))

    b_stab = ax3.bar(x_c - (w3 / 2 + gap / 2), stab, width=w3, color=PALETTE["navy"], label="Unseen 5.2-yr Rank r")
    b_hr = ax3.bar(x_c + (w3 / 2 + gap / 2), exc_hr, width=w3, color=PALETTE["crimson"], label="Excess Cox Hazard (HR - 1.0)")

    for b, val in zip(b_stab, stab):
        ax3.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#12324F")
    for b, hr_val, ev, pv in zip(b_hr, hrs, exc_hr, pvals):
        if np.isfinite(hr_val):
            sig = "ns" if (not np.isfinite(pv) or pv >= 0.05) else ("***" if pv < 1e-3 else "*")
            ax3.text(b.get_x() + b.get_width() * 0.58, ev + 0.014, f"{hr_val:.2f}\n({sig})", ha="center", va="bottom", fontsize=7.7, fontweight="semibold", color="#991B1B")

    ax3.set_xticks(x_c)
    ax3.set_xticklabels([xtick_map.get(k, k) for k in sub_c["Variant_Key"]], fontsize=8.1)
    ax3.set_xlim(-0.55, len(sub_c) - 0.35)
    ax3.set_ylim(0, max(float(np.max(stab)), float(np.max(exc_hr)), 0.5) * 1.24)
    ax3.set_ylabel("5.2-yr Rank r  |  Excess Cox Hazard (HR - 1)")
    ax3.set_title("c  Rank Consistency & Stage-Dependent Cox HR", loc="left", pad=8)
    ax3.grid(axis="y", linestyle="--", alpha=0.32)
    ax3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.subplots_adjust(left=0.145, right=0.988, bottom=0.17, top=0.90)
    save_dual_format(fig, out_dir, "Fig6_Controlled_Ablation_and_Spectra_Only_Agreement")


# ============================================================================
# PURE MATPLOTLIB EXTENDED DATA FLOWCHARTS (ED FIG. 1 TO ED FIG. 3)
# ============================================================================
def _draw_node(ax, cx: float, cy: float, w: float, h: float, title: str, lines: List[str], kind: str = "box") -> None:
    if kind == "pill":
        patch = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.0,rounding_size=0.36", facecolor="#F6C3BD", edgecolor="#111111", lw=1.4)
        ax.add_patch(patch)
    elif kind == "end":
        patch = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="square,pad=0.0", facecolor="#CBEAC0", edgecolor="#111111", lw=1.4)
        ax.add_patch(patch)
    elif kind == "diamond":
        pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
        ax.add_patch(Polygon(pts, closed=True, facecolor="#FDF0A6", edgecolor="#111111", lw=1.4))
    else:
        patch = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="square,pad=0.0", facecolor="#FFFFFF", edgecolor="#111111", lw=1.4)
        ax.add_patch(patch)

    all_lines = [(title, True)] + [(ln, False) for ln in lines]
    step = 0.28 if len(all_lines) <= 3 else 0.24
    y0 = cy + (len(all_lines) - 1) * step / 2.0
    for idx, (txt, is_bold) in enumerate(all_lines):
        ax.text(cx, y0 - idx * step, txt, ha="center", va="center", fontsize=8.8 if is_bold else 8.1, fontweight="bold" if is_bold else "normal", color="#111111")


def _arrow(ax, x0: float, y0: float, x1: float, y1: float) -> None:
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "-|>", "color": "#111111", "lw": 1.35, "mutation_scale": 11})


def plot_extended_data_schematics(df: pd.DataFrame, out_dir: Path) -> None:
    """Render ED_Fig1, ED_Fig2, and ED_Fig3 locally using pure Matplotlib vector primitives."""
    n_tot = len(df)
    n_shhs = int((df["cohort"] == "SHHS").sum())
    n_mesa = int((df["cohort"] == "MESA").sum())
    n_abc = int((df["cohort"] == "ABC").sum())
    n_val = int((df["split_role"] == "shhs1_healthy_val").sum())

    # ED Fig. 1: Multi-Cohort Study Architecture
    fig1, ax = plt.subplots(figsize=(10.6, 5.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    _draw_node(ax, 2.1, 5.6, 3.2, 0.9, "SHHS Cohort", [f"{n_shhs:,} PSGs (125 / 128 Hz)"], "pill")
    _draw_node(ax, 6.0, 5.6, 3.2, 0.9, "MESA Exam 5 Subset", [f"{n_mesa:,} PSGs (256 Hz)"], "pill")
    _draw_node(ax, 9.9, 5.6, 3.2, 0.9, "ABC Randomized Trial", [f"{n_abc:,} PSGs (256 Hz)"], "pill")
    _draw_node(ax, 6.0, 4.1, 5.0, 1.05, "Local C4–M1 Harmonization", ["0.3–35 Hz zero-phase filter · 100 Hz resampling", f"{n_tot:,} EDFs → anonymized local tensors"], "box")
    _draw_node(ax, 6.0, 2.5, 2.9, 1.2, "Cohort & ID", ["Partition?"], "diamond")
    _draw_node(ax, 2.1, 0.9, 3.2, 1.15, "Local Identity Vault", ["Surrogate ID ↔ NSRR key", "Isolated offline in private_keys/"], "box")
    _draw_node(ax, 6.0, 0.9, 3.3, 1.15, "Lower-Risk Calibration", ["Transformer vs 40-feat. GBDT", f"SHHS1 Val bias fit (n = {n_val:,})"], "box")
    _draw_node(ax, 9.9, 0.9, 3.2, 1.15, "Multi-Cohort Audits", ["OSA, 5.2-yr rank & Cox survival", "MESA subset & ABC trial audits"], "end")

    ax.plot([2.1, 2.1, 6.0], [5.15, 4.88, 4.88], color="#111111", lw=1.35)
    ax.plot([9.9, 9.9, 6.0], [5.15, 4.88, 4.88], color="#111111", lw=1.35)
    _arrow(ax, 6.0, 5.15, 6.0, 4.63)
    _arrow(ax, 6.0, 3.57, 6.0, 3.10)
    ax.plot([4.55, 2.1], [2.5, 2.5], color="#111111", lw=1.35)
    _arrow(ax, 2.1, 2.5, 2.1, 1.48)
    _arrow(ax, 6.0, 1.90, 6.0, 1.48)
    ax.plot([7.45, 9.9], [2.5, 2.5], color="#111111", lw=1.35)
    _arrow(ax, 9.9, 2.5, 9.9, 1.48)
    _arrow(ax, 7.65, 0.9, 8.30, 0.9)
    save_dual_format(fig1, out_dir, "ED_Fig1_Three_Cohort_Study_Architecture")

    # ED Fig. 2: Homologous C4-M1 Signal Pipeline
    fig2, ax = plt.subplots(figsize=(10.8, 4.9))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    _draw_node(ax, 1.8, 4.6, 2.8, 0.9, "SHHS1 & SHHS2", ["C4–A1 (125 / 128 Hz, μV)"], "pill")
    _draw_node(ax, 1.8, 2.8, 2.8, 0.9, "MESA Exam 5", ["C4–M1 (256 Hz, mV × 10³)"], "pill")
    _draw_node(ax, 1.8, 1.0, 2.8, 0.9, "ABC Trial", ["Digital C4 − M1 (256 Hz)"], "pill")
    _draw_node(ax, 5.0, 2.8, 2.5, 1.85, "Zero-Phase DSP", ["Int16 gain scaling", "0.3–35 Hz Butterworth", "Polyphase → 100 Hz", "Clip [−500, +500] μV"], "box")
    _draw_node(ax, 7.8, 2.8, 2.2, 1.55, "Epoch Sync", ["30-s sleep epochs", "Trim wake > 30 min", "AASM + Events"], "box")
    _draw_node(ax, 10.4, 2.8, 2.1, 1.2, "Dual", ["Output"], "diamond")
    _draw_node(ax, 10.4, 4.6, 2.7, 1.1, "Sequence Tensor", ["64-bin Welch log10 PSD", "float16 + Stage & Events"], "end")
    _draw_node(ax, 10.4, 1.0, 2.7, 1.1, "40 Biomarkers", ["7 macro + 5 stage %", "28 stage-band medians"], "end")

    ax.plot([3.2, 3.5, 3.5], [4.6, 4.6, 2.8], color="#111111", lw=1.35)
    ax.plot([3.2, 3.5, 3.5], [1.0, 1.0, 2.8], color="#111111", lw=1.35)
    _arrow(ax, 3.2, 2.8, 3.75, 2.8)
    _arrow(ax, 6.25, 2.8, 6.70, 2.8)
    _arrow(ax, 8.90, 2.8, 9.35, 2.8)
    _arrow(ax, 10.4, 3.40, 10.4, 4.05)
    _arrow(ax, 10.4, 2.20, 10.4, 1.55)
    save_dual_format(fig2, out_dir, "ED_Fig2_Homologous_C4M1_Signal_Pipeline")

    # ED Fig. 3: SleepBrainAgeTransformer & Frozen Linear Residualization
    fig3, ax = plt.subplots(figsize=(10.8, 5.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    _draw_node(ax, 1.8, 4.6, 2.7, 0.9, "64-Bin Log-PSD", ["Full-train Z-norm + GELU"], "pill")
    _draw_node(ax, 1.8, 2.8, 2.7, 0.9, "AASM Hypnogram", ["Embedding(6 → 128)"], "pill")
    _draw_node(ax, 1.8, 1.0, 2.7, 0.9, "Nocturnal Events", ["Linear(3 → 128)"], "pill")
    _draw_node(ax, 4.9, 2.8, 2.35, 1.65, "Ultradian Stem", ["Token sum + Conv1D", "k = 5 · GELU · Drop 0.2", "PosEnc (T = 1,200)"], "box")
    _draw_node(ax, 7.65, 2.8, 2.35, 1.65, "Transformer ×3", ["Pre-LN (d = 128, 4 heads)", "FFN 256 · Mask M_pad", "Whole-night context"], "box")
    _draw_node(ax, 10.4, 4.6, 2.6, 1.15, "5-Seed Ensemble Head", ["FP32 Salience Gate", "K=5 seeds mean ŷ_ens"], "box")
    _draw_node(ax, 10.4, 2.8, 2.3, 1.2, "SHHS1 Val", ["Bias Fit"], "diamond")
    _draw_node(ax, 10.4, 1.0, 2.7, 1.2, "Calibrated BAG_adj", ["(ŷ − y) − (α_val y + β_val)", "Frozen across all cohorts"], "end")

    ax.plot([3.15, 3.45, 3.45], [4.6, 4.6, 2.8], color="#111111", lw=1.35)
    ax.plot([3.15, 3.45, 3.45], [1.0, 1.0, 2.8], color="#111111", lw=1.35)
    _arrow(ax, 3.15, 2.8, 3.72, 2.8)
    _arrow(ax, 6.08, 2.8, 6.47, 2.8)
    ax.plot([8.83, 8.95, 8.95], [2.8, 2.8, 4.6], color="#111111", lw=1.35)
    _arrow(ax, 8.95, 4.6, 9.10, 4.6)
    _arrow(ax, 10.4, 4.02, 10.4, 3.40)
    _arrow(ax, 10.4, 2.20, 10.4, 1.60)
    save_dual_format(fig3, out_dir, "ED_Fig3_SleepBrainAgeTransformer_Architecture")



def plot_ed_fig4_multiseed_stability_and_ensemble(res_dir: Path, out_dir: Path) -> None:
    """ED Fig. 4: 4-Panel Multi-Seed Reproducibility (Mean ± SD across K seeds) & K-Seed Deep Ensemble Benchmark."""
    per_csv = res_dir / "multiseed_per_seed_metrics.csv"
    sum_csv = res_dir / "multiseed_summary_mean_sd_ci95.csv"
    ens_csv = res_dir / "multiseed_ensemble_metrics.csv"
    if not (per_csv.exists() and sum_csv.exists()):
        return

    per_seed_df = pd.read_csv(per_csv)
    sum_df = pd.read_csv(sum_csv)
    ensemble_df = pd.read_csv(ens_csv) if ens_csv.exists() else pd.DataFrame()
    if sum_df.empty:
        return

    num_seeds = int(sum_df["Num_Seeds"].iloc[0]) if "Num_Seeds" in sum_df.columns else per_seed_df["Seed"].nunique()
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.2), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    labels = sum_df["Short_Label"].tolist()
    vkeys = sum_df["Variant_Key"].tolist()
    y_pos = np.arange(len(vkeys))
    ens_map = ensemble_df.set_index("Variant_Key").to_dict("index") if not ensemble_df.empty else {}
    rng = np.random.default_rng(42)

    h = 0.36
    shhs_m = sum_df["SHHS1_Test_MAE_Mean"].to_numpy(dtype=np.float64)
    shhs_sd = np.nan_to_num(sum_df["SHHS1_Test_MAE_SD"].to_numpy(dtype=np.float64), nan=0.0)
    mesa_m = np.nan_to_num(sum_df["MESA_ZeroShot_MAE_Mean"].to_numpy(dtype=np.float64), nan=0.0)
    mesa_sd = np.nan_to_num(sum_df["MESA_ZeroShot_MAE_SD"].to_numpy(dtype=np.float64), nan=0.0)

    ax_a.barh(y_pos - h / 2, shhs_m, xerr=shhs_sd, height=h, color="#1E4E79", alpha=0.86, capsize=2.5, label=f"SHHS1 Test (Mean ± SD, K={num_seeds})")
    ax_a.barh(y_pos + h / 2, mesa_m, xerr=mesa_sd, height=h, color="#2A8C76", alpha=0.86, capsize=2.5, label=f"MESA Zero-Shot (Mean ± SD, K={num_seeds})")
    for idx, vk in enumerate(vkeys):
        sub_s = per_seed_df[per_seed_df["Variant_Key"] == vk]
        j1 = rng.uniform(-0.07, 0.07, size=len(sub_s))
        ax_a.scatter(sub_s["SHHS1_Test_MAE"], np.full(len(sub_s), idx - h / 2) + j1, s=13, color="#0B2239", alpha=0.72, zorder=4)
        if sub_s["MESA_ZeroShot_MAE"].notna().any():
            ax_a.scatter(sub_s["MESA_ZeroShot_MAE"], np.full(len(sub_s), idx + h / 2) + j1, s=13, color="#0B3B2E", alpha=0.72, zorder=4)
        er = ens_map.get(vk, {})
        if np.isfinite(er.get("SHHS1_Test_MAE", np.nan)):
            ax_a.scatter([er["SHHS1_Test_MAE"]], [idx - h / 2], marker="D", s=34, color="#FFD166", edgecolors="#111111", lw=0.8, zorder=6, label=f"{num_seeds}-Seed Ensemble" if idx == 0 else None)
        if np.isfinite(er.get("MESA_ZeroShot_MAE", np.nan)):
            ax_a.scatter([er["MESA_ZeroShot_MAE"]], [idx + h / 2], marker="D", s=34, color="#FFD166", edgecolors="#111111", lw=0.8, zorder=6)

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels)
    ax_a.invert_yaxis()
    max_x = float(np.nanmax(np.concatenate([shhs_m + shhs_sd, mesa_m + mesa_sd, [8.0]])))
    ax_a.set_xlim(0, max_x * 1.56)
    ax_a.set_xlabel("Mean Absolute Error (years)")
    ax_a.set_title(f"a  Multi-Seed Prediction Accuracy & {num_seeds}-Seed Deep Ensemble", loc="left")
    ax_a.grid(axis="x", linestyle="--", alpha=0.28)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.4)

    r_m = np.nan_to_num(sum_df["SHHS_Unseen_5yr_Stability_r_Mean"].to_numpy(dtype=np.float64), nan=0.0)
    r_sd = np.nan_to_num(sum_df["SHHS_Unseen_5yr_Stability_r_SD"].to_numpy(dtype=np.float64), nan=0.0)
    ax_b.bar(y_pos, r_m, yerr=r_sd, width=0.52, color="#0072B2", alpha=0.82, capsize=3.0, label="Single-Seed Mean ± SD")
    for idx, vk in enumerate(vkeys):
        sub_s = per_seed_df[per_seed_df["Variant_Key"] == vk]["SHHS_Unseen_5yr_Stability_r"].dropna()
        if len(sub_s):
            ax_b.scatter(np.full(len(sub_s), idx) + rng.uniform(-0.11, 0.11, size=len(sub_s)), sub_s, s=16, color="#102A43", alpha=0.72, zorder=4)
        er = ens_map.get(vk, {})
        if np.isfinite(er.get("SHHS_Unseen_5yr_Stability_r", np.nan)):
            ax_b.scatter([idx], [er["SHHS_Unseen_5yr_Stability_r"]], marker="D", s=40, color="#FFD166", edgecolors="#111111", lw=0.9, zorder=6, label=f"{num_seeds}-Seed Ensemble" if idx == 0 else None)
    ax_b.set_xticks(y_pos)
    ax_b.set_xticklabels(labels, rotation=24, ha="right")
    ax_b.set_ylabel("Unseen 5.20-Yr Paired Rank Correlation (r)")
    ax_b.set_title("b  Multi-Year Longitudinal Rank Stability Across Seeds", loc="left")
    ax_b.grid(axis="y", linestyle="--", alpha=0.28)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    hr_m = sum_df["SHHS_Mortality_HR_per5yr_Mean"].to_numpy(dtype=np.float64)
    hr_sd = np.nan_to_num(sum_df["SHHS_Mortality_HR_per5yr_SD"].to_numpy(dtype=np.float64), nan=0.0)
    ax_c.axhline(1.0, ls="--", lw=1.2, color="#64748B", label="Null Hazard (HR = 1.00)")
    valid_hr = np.isfinite(hr_m) & (hr_m > 0.2) & (hr_m < 5.0)
    if np.any(valid_hr):
        ax_c.errorbar(y_pos[valid_hr], hr_m[valid_hr], yerr=hr_sd[valid_hr], fmt="o", color="#C0394B", markersize=6.5, lw=1.8, capsize=3.5, label="Single-Seed Mean ± SD")
        for idx, vk in enumerate(vkeys):
            sub_s = per_seed_df[per_seed_df["Variant_Key"] == vk]["SHHS_Mortality_HR_per5yr"].dropna()
            sub_s = sub_s[(sub_s > 0.2) & (sub_s < 5.0)]
            if len(sub_s):
                ax_c.scatter(np.full(len(sub_s), idx) + rng.uniform(-0.10, 0.10, size=len(sub_s)), sub_s, s=16, color="#7F1D1D", alpha=0.65, zorder=4)
            er = ens_map.get(vk, {})
            ehr = er.get("SHHS_Mortality_HR_per5yr", np.nan)
            if np.isfinite(ehr) and 0.2 < ehr < 5.0:
                ax_c.scatter([idx], [ehr], marker="D", s=40, color="#FFD166", edgecolors="#111111", lw=0.9, zorder=6, label=f"{num_seeds}-Seed Ensemble" if idx == 0 else None)
        y_lo = min(0.92, float(np.nanmin(hr_m[valid_hr] - hr_sd[valid_hr])) - 0.04)
        y_hi = max(1.24, float(np.nanmax(hr_m[valid_hr] + hr_sd[valid_hr])) + 0.08)
        ax_c.set_ylim(max(0.1, y_lo), y_hi)
    ax_c.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax_c.set_xticks(y_pos)
    ax_c.set_xticklabels(labels, rotation=24, ha="right")
    ax_c.set_ylabel("Adjusted Cox Mortality HR (per +5 yr BAG_adj)")
    ax_c.set_title("c  All-Cause Mortality Hazard Stability Across Seeds", loc="left")
    ax_c.grid(axis="y", linestyle="--", alpha=0.28)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    ax_d.axhline(1.0, ls="--", lw=1.1, color="#B91C1C", label="Uniform Pooling (1.0x)")
    sx = np.arange(len(STAGE_ORDER))
    w_s = 0.26
    for offset, vk, col, leg in [
        (-w_s, "1_pure_c4m1_wearable", "#117864", f"V1 Spectra-Only (K={num_seeds} seeds)"),
        (0.0, "7_full_trimodal_salience", "#1E4E79", f"V7 Tri-Modal (K={num_seeds} seeds)"),
        (+w_s, "primary_locked_trimodal", "#56B4E9", f"Primary Tri-Modal (K={num_seeds} seeds)"),
    ]:
        if "Test_SER_Wake" not in per_seed_df.columns:
            continue
        sub_v = per_seed_df[per_seed_df["Variant_Key"] == vk]
        if sub_v.empty:
            continue
        means_s = [float(sub_v[f"Test_SER_{st}"].mean()) for st in STAGE_ORDER]
        sds_s = [float(sub_v[f"Test_SER_{st}"].std(ddof=1)) if len(sub_v) > 1 else 0.0 for st in STAGE_ORDER]
        if any(np.isfinite(means_s)):
            ax_d.bar(sx + offset, np.nan_to_num(means_s, nan=0.0), yerr=np.nan_to_num(sds_s, nan=0.0), width=w_s, color=col, alpha=0.86, capsize=2.5, label=leg)

    _, d_ymax = ax_d.get_ylim()
    ax_d.set_ylim(0, max(1.45, d_ymax * 1.24))
    ax_d.set_xticks(sx)
    ax_d.set_xticklabels(STAGE_ORDER, fontweight="bold")
    ax_d.set_ylabel("Salience Enrichment Ratio (Mean ± SD across seeds)")
    ax_d.set_title("d  Salience Gate Pooling Reproducibility Across Seeds", loc="left")
    ax_d.grid(axis="y", linestyle="--", alpha=0.28)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.4)

    save_dual_format(fig, out_dir, "ED_Fig4_MultiSeed_Stability_and_Deep_Ensemble")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 3 (100% Local Hard-Drive): Export Nature Aging publication & Extended Data figures (PDF + 600-DPI PNG)."
    )
    parser.add_argument("--results-dir", type=str, default="", help="Path to local 'results_brain_age/' folder from Step 2")
    parser.add_argument("--out-dir", type=str, default="", help="Output directory for vector PDF and 600-DPI PNG figures")
    args = parser.parse_args()

    res_dir = resolve_local_results_dir(args.results_dir)
    out_dir = resolve_out_dir(args.out_dir, res_dir)

    print("[STEP 3 - LOCAL PUBLICATION FIGURE EXPORT]")
    print(f"  - Reading local results from : {res_dir}")
    print(f"  - Saving PDF & PNG figures to: {out_dir}")

    pred_csv = res_dir / "all_cohorts_brain_age_predictions.csv"
    if pred_csv.exists():
        df = pd.read_csv(pred_csv)
        shhs_pair_csv = res_dir / "shhs_longitudinal_5yr_pairs.csv"
        abc_pair_csv = res_dir / "abc_rct_paired_9month_outcomes.csv"
        paired_shhs = pd.read_csv(shhs_pair_csv) if shhs_pair_csv.exists() else pd.DataFrame()
        paired_abc = pd.read_csv(abc_pair_csv) if abc_pair_csv.exists() else pd.DataFrame()

        print(f"\n[1/3] Loaded {len(df):,} scored recordings. Rendering Main Figures 1–4...")
        plot_fig1_normative_calibration(df, out_dir)
        plot_fig2_osa_longitudinal_mortality(df, paired_shhs, res_dir, out_dir)
        plot_fig3_mesa_multiethnic(df, res_dir, out_dir)
        plot_fig4_abc_intervention(paired_abc, out_dir)

        print("\n[2/3] Rendering Main Figures 5–6 (Salience Gate SER & Controlled V0–V7 Ablations)...")
        plot_fig5_salience_pooling(res_dir, out_dir)
        plot_fig6_ablation_and_agreement(res_dir, out_dir)

        print("\n[3/3] Rendering Extended Data Figures 1–3 (Methodological Flowcharts)...")
        plot_extended_data_schematics(df, out_dir)
        plot_ed_fig4_multiseed_stability_and_ensemble(res_dir, out_dir)

    print(f"\n[DONE] All 9 publication & Extended Data figures exported locally to: {out_dir}")


if __name__ == "__main__":
    main()
