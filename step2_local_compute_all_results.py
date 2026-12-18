#!/usr/bin/env python3
"""
Step 2 (100% LOCAL HARD-DRIVE EDITION — Unified Model Training, Ablations & Statistical Audits):
Computes ALL models, controlled ablations, clinical/survival associations, sensitivity checks,
and Salience Gate Enrichment Ratio (SER) tables reported in the Nature Aging manuscript directly
on your local hard drive (Apple Silicon MPS, NVIDIA CUDA, or Multi-Core CPU).

Zero cloud upload, zero archive extraction, and zero raw patient identifier access!
Reads strictly from `<data-dir>/harmonized_brain_age_features.csv` and `<data-dir>/sequences/*.npz`,
and saves all anonymized tables and PyTorch checkpoints into `<results-dir>/` (`results_brain_age/`).

Unified Computation Stages:
  [Stage 1] Lower-risk SHHS1 reference split (70% Train / 15% Val / 15% Test, seed=42) & Table 1 summary.
  [Stage 2] Primary Locked Protocol (Step-2 leading 1,200-epoch window):
            - 40-feature HistGradientBoostingRegressor + 15-repeat permutation attribution (ED Table 2B).
            - Primary SleepBrainAgeTransformer (498,050 params) + validation-frozen linear residualization.
            - Sex, decade, and octogenarian tail (>=80 yr) calibration audits (ED Table 3A).
            - Legacy SHHS1 sleep/wake-only default-N2 exclusion sensitivity audit.
            - Unseen SHHS1 right-open AHI strata [0,5), [5,15), [15,30), >=30 & adjusted slopes (ED Table 3B).
            - Paired 5.20-year SHHS1-SHHS2 longitudinal rank consistency (ED Table 3C).
            - Multivariable Breslow Cox all-cause mortality (HR per +5 yr & 1-SD, Harrell's C, 2-yr landmark; ED Table 3D).
            - Zero-shot MESA Exam 5 subgroup accuracy, 95% CIs, ANCOVA, and residual age slope (ED Table 4A).
            - Complete-case ABC Trial assigned-arm contrasts, change regression & Leave-One-Out audit (ED Table 4B-C).
  [Stage 3] Controlled 8-Variant Modality & Architectural Ablation Suite (V0..V7, unified midpoint-cropped
            and pre/post-Conv1D zero-masked protocol; ED Table 5):
            - Paired Delta-MAE 95% CIs vs V7, V1-vs-V7 Bland-Altman 95% Limits of Agreement,
              2,000-replicate paired participant bootstrap Delta-r on unseen longitudinal pairs, and 1-SD Cox HRs.
  [Stage 4] Terminal Salience Gate Enrichment Ratio (SER_t = L_i * alpha_t) Profiling (V1 vs V7; ED Table 6):
            - Stage-conditional SER (complete-5-stage Friedman chi^2, one-sample Wilcoxon vs 1.00x, Wilcoxon vs Wake,
              default-N2-excluded SER), 20-bin overnight trajectories, quartiles, clock hours, micro-event states,
              and deterministic representative test night.
"""

import argparse
import math
import os
import random
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PSG_ROOT = Path("/Volumes/My Passport/PSG SleepData Datasets")
MAX_EPOCHS_NIGHT = 1200  # Up to 10.0 hours of consecutive 30-second epochs
DEFAULT_10_SEEDS = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]

STAGE_MAP = {0: "Wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}
STAGE_ORDER = ["Wake", "N1", "N2", "N3", "REM"]
QUARTILE_LABELS = [
    "Q1 (0-25% Early Night)",
    "Q2 (25-50% Mid-Early)",
    "Q3 (50-75% Mid-Late)",
    "Q4 (75-100% Late Night)",
]


@dataclass(frozen=True)
class ModelVariant:
    key: str
    display_name: str
    use_stage: bool = False
    use_events: bool = False
    use_conv: bool = True
    use_pos_enc: bool = True
    num_layers: int = 3
    pooling: str = "salience"  # "salience" or "mean"


PURE_C4M1_VARIANT = ModelVariant(
    key="1_pure_c4m1_wearable",
    display_name="V1. Spectra-Only C4-M1 (No Stage/Events)",
    use_stage=False,
    use_events=False,
    use_conv=True,
    use_pos_enc=True,
    num_layers=3,
    pooling="salience",
)

BIMODAL_VARIANT = ModelVariant(
    key="2_bimodal_spec_stage",
    display_name="V2. Bi-Modal (C4-M1 Spectra + 5 Stages)",
    use_stage=True,
    use_events=False,
)

MEAN_POOL_VARIANT = ModelVariant(
    key="6_masked_mean_pooling",
    display_name="V6. Tri-Modal w/ Uniform Masked Mean Pool",
    use_stage=True,
    use_events=True,
    pooling="mean",
)

FULL_TRIMODAL_VARIANT = ModelVariant(
    key="7_full_trimodal_salience",
    display_name="V7. Full Tri-Modal (Unified Salience Gate)",
    use_stage=True,
    use_events=True,
    use_conv=True,
    use_pos_enc=True,
    num_layers=3,
    pooling="salience",
)

FULL_ABLATION_VARIANTS: List[ModelVariant] = [
    PURE_C4M1_VARIANT,
    BIMODAL_VARIANT,
    ModelVariant(
        key="3_no_local_conv1d",
        display_name="V3. Tri-Modal w/o 2.5-min Conv1D Stem",
        use_stage=True,
        use_events=True,
        use_conv=False,
    ),
    ModelVariant(
        key="4_no_positional_enc",
        display_name="V4. Tri-Modal w/o Positional Encoding",
        use_stage=True,
        use_events=True,
        use_pos_enc=False,
    ),
    ModelVariant(
        key="5_no_self_attention",
        display_name="V5. Tri-Modal w/o Self-Attention (0 Layers)",
        use_stage=True,
        use_events=True,
        num_layers=0,
    ),
    MEAN_POOL_VARIANT,
    FULL_TRIMODAL_VARIANT,
]

CORE_ABLATION_VARIANTS: List[ModelVariant] = [
    PURE_C4M1_VARIANT,
    BIMODAL_VARIANT,
    MEAN_POOL_VARIANT,
    FULL_TRIMODAL_VARIANT,
]


def set_deterministic_seed(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for deterministic local reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def is_writable_dir(folder: Path) -> bool:
    probe = folder
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return os.access(probe, os.W_OK)


def resolve_local_data_dir(explicit_data_dir: str) -> Path:
    """Locate 'processed_brain_age/' directly on the local hard drive."""
    if explicit_data_dir:
        d = Path(explicit_data_dir).expanduser().resolve()
        if not (d / "harmonized_brain_age_features.csv").exists():
            raise FileNotFoundError(
                f"Directory '{d}' is missing 'harmonized_brain_age_features.csv'. Run Step 1 first."
            )
        return d

    candidates: List[Path] = [
        DEFAULT_PSG_ROOT / "processed_brain_age",
        SCRIPT_DIR / "PSG SleepData Datasets" / "processed_brain_age",
        SCRIPT_DIR / "processed_brain_age",
        SCRIPT_DIR.parent / "processed_brain_age",
        Path("/Volumes/My Passport/processed_brain_age"),
    ]
    if Path.cwd() != Path("/") and is_writable_dir(Path.cwd()):
        candidates.append(Path.cwd() / "processed_brain_age")

    for cand in candidates:
        if (
            os.access(cand, os.R_OK)
            and (cand / "harmonized_brain_age_features.csv").exists()
            and (cand / "sequences").exists()
        ):
            return cand

    raise FileNotFoundError(
        "\n[ERROR] Could not find local 'processed_brain_age/' folder!\n"
        "  -> Run Step 1 locally first:\n"
        "       python step1_local_process_data.py --resume\n"
        "  -> Or pass --data-dir \"/path/to/processed_brain_age\""
    )


def resolve_local_results_dir(explicit_results_dir: str, data_dir: Path) -> Path:
    """Save outputs directly onto the local hard drive right next to 'processed_brain_age/'."""
    if explicit_results_dir:
        r = Path(explicit_results_dir).expanduser().resolve()
        r.mkdir(parents=True, exist_ok=True)
        return r

    candidates: List[Path] = []
    if data_dir.name == "processed_brain_age" and is_writable_dir(data_dir.parent):
        candidates.append(data_dir.parent / "results_brain_age")
    if DEFAULT_PSG_ROOT.exists() and is_writable_dir(DEFAULT_PSG_ROOT):
        candidates.append(DEFAULT_PSG_ROOT / "results_brain_age")
    if is_writable_dir(SCRIPT_DIR):
        candidates.append(SCRIPT_DIR / "results_brain_age")
    if Path.cwd() != Path("/") and is_writable_dir(Path.cwd()):
        candidates.append(Path.cwd() / "results_brain_age")
    candidates.append(Path.home() / "Documents" / "results_brain_age")

    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        except OSError:
            continue

    fallback = Path(tempfile.gettempdir()) / "results_brain_age"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def select_local_device() -> Tuple[torch.device, bool]:
    """Prioritize Apple Silicon Metal GPU (mps) on Mac, CUDA on Linux/Windows PC, or multi-core CPU."""
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), False
    if torch.cuda.is_available():
        return torch.device("cuda"), True
    return torch.device("cpu"), False


def ensure_default_n2_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Populate `is_default_n2_only` if running on an archive generated before that column was added."""
    out = df.copy()
    if "is_default_n2_only" not in out.columns:
        req = ["pct_N1", "pct_N3", "pct_REM", "arousal_index_calc"]
        if all(c in out.columns for c in req):
            out["is_default_n2_only"] = (
                (out["pct_N1"].fillna(0.0) == 0.0)
                & (out["pct_N3"].fillna(0.0) == 0.0)
                & (out["pct_REM"].fillna(0.0) == 0.0)
                & (out["arousal_index_calc"].fillna(0.0) == 0.0)
            ).astype(int)
        else:
            out["is_default_n2_only"] = 0
    return out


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


# ============================================================================
# DATASETS & TRANSFORMER ARCHITECTURES
# ============================================================================
def preload_all_sequences_to_ram(
    df: pd.DataFrame, seq_dir: Path
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Preload compact float16/int8 .npz sequences into RAM once (< 1 GB for 8,736 nights)
    to eliminate repetitive disk I/O across 5-10 independent seeds."""
    t0 = time.time()
    uniq_files = df["seq_file"].dropna().unique().tolist()
    cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    total_bytes = 0
    for idx, fname in enumerate(uniq_files, start=1):
        sf = str(fname)
        with np.load(seq_dir / sf) as arr:
            lp = arr["log_psd"].astype(np.float16)
            st = arr["stages"].astype(np.int8)
            ev = arr["events"].astype(np.int8)
        cache[sf] = (lp, st, ev)
        total_bytes += lp.nbytes + st.nbytes + ev.nbytes
        if idx % 2500 == 0 or idx == len(uniq_files):
            print(f"  [RAM Cache] Loaded {idx:,}/{len(uniq_files):,} sequences ({total_bytes / (1024**2):.1f} MB) in {time.time() - t0:.1f}s")
    return cache


class WholeNightSleepDataset(Dataset):
    """Dataset serving whole-night 64-bin log-PSD sequences, AASM stages, and nocturnal events.
    - crop_mode='leading': Primary locked protocol ([:1200]).
    - crop_mode='midpoint': Controlled ablation suite (sleep-midpoint centered 1,200-epoch window).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        seq_dir: Path,
        spec_mean: np.ndarray,
        spec_std: np.ndarray,
        crop_mode: str = "leading",
        ram_cache: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    ):
        self.df = df.reset_index(drop=True)
        self.seq_dir = seq_dir
        self.spec_mean = spec_mean.astype(np.float32)
        self.spec_std = np.maximum(spec_std.astype(np.float32), 1e-4)
        self.crop_mode = crop_mode
        self.ram_cache = ram_cache

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        sf = str(row["seq_file"])
        if self.ram_cache is not None and sf in self.ram_cache:
            lp_raw, st_raw, ev_raw = self.ram_cache[sf]
            log_psd = lp_raw.astype(np.float32)
            stages = st_raw.astype(np.int64)
            events = np.log1p(np.maximum(ev_raw.astype(np.float32), 0.0))
        else:
            with np.load(self.seq_dir / sf) as arr:
                log_psd = arr["log_psd"].astype(np.float32)
                stages = arr["stages"].astype(np.int64)
                events = np.log1p(np.maximum(arr["events"].astype(np.float32), 0.0))

        stages = np.where(stages < 0, 5, stages)
        total_len = len(stages)

        if total_len > MAX_EPOCHS_NIGHT:
            start = ((total_len - MAX_EPOCHS_NIGHT) // 2) if self.crop_mode == "midpoint" else 0
            log_psd = log_psd[start : start + MAX_EPOCHS_NIGHT]
            stages = stages[start : start + MAX_EPOCHS_NIGHT]
            events = events[start : start + MAX_EPOCHS_NIGHT]
            length = MAX_EPOCHS_NIGHT
        else:
            length = total_len

        x_spec = np.zeros((MAX_EPOCHS_NIGHT, 64), dtype=np.float32)
        x_stage = np.full(MAX_EPOCHS_NIGHT, 5, dtype=np.int64)
        x_ev = np.zeros((MAX_EPOCHS_NIGHT, 3), dtype=np.float32)
        pad_mask = np.ones(MAX_EPOCHS_NIGHT, dtype=bool)

        x_spec[:length] = (log_psd[:length] - self.spec_mean) / self.spec_std
        x_stage[:length] = stages[:length]
        x_ev[:length] = events[:length]
        pad_mask[:length] = False

        age_val = float(row["age"]) if pd.notna(row["age"]) else np.nan
        return {
            "spec": torch.from_numpy(x_spec),
            "stage": torch.from_numpy(x_stage),
            "events": torch.from_numpy(x_ev),
            "pad_mask": torch.from_numpy(pad_mask),
            "age": torch.tensor(age_val, dtype=torch.float32),
            "idx": torch.tensor(idx, dtype=torch.long),
        }


class PrimarySleepBrainAgeTransformer(nn.Module):
    """Primary locked tri-modal SleepBrainAgeTransformer (498,050 trainable parameters)."""

    def __init__(
        self,
        base_age: float = 61.43,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.register_buffer("base_age", torch.tensor(float(base_age), dtype=torch.float32))
        self.spec_proj = nn.Sequential(
            nn.Linear(64, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.stage_emb = nn.Embedding(6, d_model)
        self.ev_proj = nn.Linear(3, d_model)
        self.conv_stem = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        pe = torch.zeros(MAX_EPOCHS_NIGHT, d_model)
        pos = torch.arange(0, MAX_EPOCHS_NIGHT, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pos_enc", pe.unsqueeze(0))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.attn_gate = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward_with_weights(
        self,
        spec: torch.Tensor,
        stage: torch.Tensor,
        events: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.spec_proj(spec) + self.stage_emb(stage) + self.ev_proj(events)
        h = h + self.conv_stem(h.transpose(1, 2)).transpose(1, 2) + self.pos_enc[:, : h.size(1), :]
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        scores = self.attn_gate(h).squeeze(-1).float().masked_fill(pad_mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.sum(h.float() * weights.unsqueeze(-1), dim=1).to(h.dtype)
        return self.base_age + self.head(pooled).squeeze(-1), weights

    def forward(
        self,
        spec: torch.Tensor,
        stage: torch.Tensor,
        events: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        pred_age, _ = self.forward_with_weights(spec, stage, events, pad_mask)
        return pred_age


class ConfigurableSleepBrainAgeTransformer(nn.Module):
    """Unified ablation SleepBrainAgeTransformer supporting V1..V7 with boundary Conv1D zero-masking."""

    def __init__(
        self,
        variant: ModelVariant,
        base_age: float = 61.43,
        d_model: int = 128,
        nhead: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.variant = variant
        self.register_buffer("base_age", torch.tensor(float(base_age), dtype=torch.float32))
        self.spec_proj = nn.Sequential(
            nn.Linear(64, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.stage_emb = nn.Embedding(6, d_model) if variant.use_stage else None
        self.ev_proj = nn.Linear(3, d_model) if variant.use_events else None

        if variant.use_conv:
            self.conv_stem = nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.conv_stem = None

        if variant.use_pos_enc:
            pe = torch.zeros(MAX_EPOCHS_NIGHT, d_model)
            pos = torch.arange(0, MAX_EPOCHS_NIGHT, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("pos_enc", pe.unsqueeze(0))
        else:
            self.pos_enc = None

        if variant.num_layers > 0:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=variant.num_layers, enable_nested_tensor=False)
        else:
            self.encoder = None

        self.attn_gate = nn.Linear(d_model, 1) if variant.pooling == "salience" else None
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward_with_weights(
        self,
        spec: torch.Tensor,
        stage: torch.Tensor,
        events: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.spec_proj(spec)
        if self.stage_emb is not None:
            h = h + self.stage_emb(stage)
        if self.ev_proj is not None:
            h = h + self.ev_proj(events)

        if self.conv_stem is not None:
            valid_f = (~pad_mask).unsqueeze(-1).to(h.dtype)
            h_masked = h * valid_f
            h = h + self.conv_stem(h_masked.transpose(1, 2)).transpose(1, 2) * valid_f

        if self.pos_enc is not None:
            h = h + self.pos_enc[:, : h.size(1), :]

        if self.encoder is not None:
            h = self.encoder(h, src_key_padding_mask=pad_mask)

        if self.attn_gate is not None:
            scores = self.attn_gate(h).squeeze(-1).float().masked_fill(pad_mask, -1e9)
            weights = torch.softmax(scores, dim=-1)
        else:
            valid_f32 = (~pad_mask).float()
            denom = torch.clamp(valid_f32.sum(dim=-1, keepdim=True), min=1.0)
            weights = valid_f32 / denom

        pooled = torch.sum(h.float() * weights.unsqueeze(-1), dim=1).to(h.dtype)
        pred_age = self.base_age + self.head(pooled).squeeze(-1)
        return pred_age, weights

    def forward(
        self,
        spec: torch.Tensor,
        stage: torch.Tensor,
        events: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        pred_age, _ = self.forward_with_weights(spec, stage, events, pad_mask)
        return pred_age


# ============================================================================
# STATISTICAL, SURVIVAL & CLINICAL AUDIT HELPERS
# ============================================================================
def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_norm_stats(
    train_df: pd.DataFrame,
    seq_dir: Path,
    norm_scope: str = "full_train",
    seed: int = 42,
    ram_cache: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate channel-wise 64-bin spectral mean & std across ALL D_train nights ('full_train', default)
    or optional legacy 500-night subsample ('sample500')."""
    use_df = train_df.sample(n=500, random_state=seed) if (norm_scope == "sample500" and len(train_df) > 500) else train_df
    sum_x = np.zeros(64, dtype=np.float64)
    sum_x2 = np.zeros(64, dtype=np.float64)
    n_tot = 0
    for sfile in use_df["seq_file"]:
        sf = str(sfile)
        if ram_cache is not None and sf in ram_cache:
            mat = ram_cache[sf][0].astype(np.float64)
        else:
            with np.load(seq_dir / sf) as arr:
                mat = arr["log_psd"].astype(np.float64)
        sum_x += mat.sum(axis=0)
        sum_x2 += np.square(mat).sum(axis=0)
        n_tot += mat.shape[0]
    mean = (sum_x / max(1, n_tot)).astype(np.float32)
    var = np.maximum((sum_x2 / max(1, n_tot)) - np.square(mean.astype(np.float64)), 1e-8)
    return mean, np.sqrt(var).astype(np.float32)


def split_lower_risk_shhs1_reference(
    df: pd.DataFrame, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Person-disjoint 70% Train / 15% Val / 15% Test split on lower-risk SHHS1 adults
    (nsrr_ahi_hp3u < 15.0, no baseline CVD, BMI < 35.0)."""
    shhs1 = df[(df["cohort"] == "SHHS") & (df["visit"] == "shhs1") & df["age"].notna()].copy()
    if shhs1.empty:
        shhs1 = df[df["age"].notna()].copy()
        if shhs1.empty:
            raise RuntimeError("No rows with valid 'age' found across any cohort!")

    ref_mask = (
        (shhs1["ahi"].fillna(0.0) < 15.0)
        & (shhs1["has_baseline_cvd"].fillna(0) == 0)
        & (shhs1["bmi"].fillna(25.0) < 35.0)
    )
    ref_df = shhs1[ref_mask].copy()
    if len(ref_df) < 12:
        ref_df = shhs1.copy()

    rng = np.random.default_rng(seed)
    subjs = ref_df["anon_subject"].unique().copy()
    rng.shuffle(subjs)

    n = len(subjs)
    n_tr = max(1, int(0.70 * n))
    n_va = max(1, int(0.15 * n)) if n >= 3 else max(1, n - n_tr)

    tr_s = set(subjs[:n_tr])
    va_s = set(subjs[n_tr : n_tr + n_va])
    te_s = set(subjs[n_tr + n_va :]) if (n_tr + n_va) < n else va_s

    return (
        ref_df[ref_df["anon_subject"].isin(tr_s)].copy(),
        ref_df[ref_df["anon_subject"].isin(va_s)].copy(),
        ref_df[ref_df["anon_subject"].isin(te_s)].copy(),
    )


@torch.no_grad()
def predict_transformer(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds = np.zeros(len(loader.dataset), dtype=np.float32)
    non_block = device.type == "cuda"
    for batch in loader:
        out = model(
            batch["spec"].to(device, non_blocking=non_block),
            batch["stage"].to(device, non_blocking=non_block),
            batch["events"].to(device, non_blocking=non_block),
            batch["pad_mask"].to(device, non_blocking=non_block),
        )
        preds[batch["idx"].numpy()] = out.detach().float().cpu().numpy()
    return preds


def fit_frozen_age_bias(va_ages: np.ndarray, va_preds: np.ndarray) -> Tuple[float, float]:
    mask = np.isfinite(va_ages) & np.isfinite(va_preds)
    y_val = va_ages[mask]
    bag_raw_val = va_preds[mask] - y_val
    if len(np.unique(y_val)) >= 2:
        slope, intercept = np.polyfit(y_val, bag_raw_val, deg=1)
        return float(slope), float(intercept)
    return 0.0, 0.0


def eval_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    if len(yt) < 2:
        return {"n": int(len(yt)), "MAE": np.nan, "MedianAE": np.nan, "RMSE": np.nan, "Pearson_r": np.nan, "R2": np.nan}
    abs_err = np.abs(yp - yt)
    mae = float(np.mean(abs_err))
    med_ae = float(np.median(abs_err))
    rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
    r_val = float(stats.pearsonr(yt, yp)[0]) if (len(np.unique(yt)) > 1 and float(np.std(yp)) > 1e-6) else np.nan
    ss_res = float(np.sum((yp - yt) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    return {"n": int(len(yt)), "MAE": mae, "MedianAE": med_ae, "RMSE": rmse, "Pearson_r": r_val, "R2": r2}


def compute_harrell_c_index(time_yr: np.ndarray, event: np.ndarray, risk_score: np.ndarray) -> float:
    """Exact Harrell's concordance index C for right-censored survival data."""
    n = len(time_yr)
    if n < 5 or int(event.sum()) == 0:
        return np.nan
    concordant = 0.0
    permissible = 0.0
    ev_idx = np.where(event == 1)[0]
    for i in ev_idx:
        ti = time_yr[i]
        ri = risk_score[i]
        later = time_yr > ti
        if np.any(later):
            rj = risk_score[later]
            permissible += float(len(rj))
            concordant += float(np.sum(ri > rj)) + 0.5 * float(np.sum(ri == rj))
        tied_t = (time_yr == ti) & (event == 0)
        if np.any(tied_t):
            rj0 = risk_score[tied_t]
            permissible += float(len(rj0))
            concordant += float(np.sum(ri > rj0)) + 0.5 * float(np.sum(ri == rj0))
        tied_ev = (time_yr == ti) & (event == 1)
        tied_ev[i] = False
        if np.any(tied_ev):
            rje = risk_score[tied_ev]
            # Count each unordered tied-event pair once (i < j)
            j_idx = np.where(tied_ev)[0]
            j_gt = j_idx[j_idx > i]
            if len(j_gt):
                rje_gt = risk_score[j_gt]
                permissible += float(len(rje_gt))
                concordant += 0.5 * float(np.sum(ri != rje_gt)) + 0.5 * float(np.sum(ri == rje_gt))
    return float(concordant / permissible) if permissible > 0 else np.nan


def fit_breslow_cox_matrix(time_yr: np.ndarray, event: np.ndarray, X: np.ndarray, term_names: List[str]) -> Optional[Tuple[pd.DataFrame, float]]:
    """Newton-Raphson Breslow partial-likelihood Cox fitter returning full coefficient table + Harrell's C."""
    if len(time_yr) < 10 or int(event.sum()) < 3:
        return None
    order = np.argsort(-time_yr)
    t_s, e_s, X_s = time_yr[order], event[order], X[order]
    uniq_t = np.unique(t_s[e_s == 1])[::-1]
    beta = np.zeros(X.shape[1], dtype=np.float64)
    try:
        for _ in range(40):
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
            l2_p = 1e-2 if len(t_s) < 200 else 1e-6
            grad = grad + l2_p * beta
            hess = hess + l2_p * np.eye(len(beta))
            step = np.linalg.solve(hess, grad)
            beta -= step
            if np.max(np.abs(step)) < 1e-8:
                break
        cov = np.linalg.inv(hess + 1e-6 * np.eye(len(beta)))
        ses = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        zs = beta / ses
        ps = 2.0 * stats.norm.sf(np.abs(zs))
        c_idx = compute_harrell_c_index(time_yr, event, X @ beta)
        tbl = pd.DataFrame({
            "term": term_names,
            "beta": beta,
            "se": ses,
            "hr": np.exp(np.clip(beta, -25.0, 25.0)),
            "ci_lo": np.exp(np.clip(beta - 1.96 * ses, -25.0, 25.0)),
            "ci_hi": np.exp(np.clip(beta + 1.96 * ses, -25.0, 25.0)),
            "wald_z": zs,
            "p_value": ps,
            "n": len(time_yr),
            "deaths": int(event.sum()),
            "harrell_c": c_idx,
        })
        return tbl, c_idx
    except np.linalg.LinAlgError:
        return None


def compute_cox_mortality_summary(unseen_shhs_df: pd.DataFrame, bag_col: str = "bag_adj") -> Tuple[float, float, float]:
    """Return (HR_per_5yr, HR_per_1SD, p_value) on unseen SHHS1 participants (vital == 0 is death)."""
    req = ["censdate_days", "cvd_death", "age", "sex", "bmi", "ahi", "has_baseline_cvd", bag_col]
    if not all(c in unseen_shhs_df.columns for c in req):
        return np.nan, np.nan, np.nan
    s = unseen_shhs_df.dropna(subset=req).copy()
    s = s[s["censdate_days"] > 0].copy()
    if len(s) < 10:
        return np.nan, np.nan, np.nan
    event = (s["cvd_death"] == 0).astype(int).to_numpy()
    if int(event.sum()) < 3:
        return np.nan, np.nan, np.nan
    time_yr = (s["censdate_days"] / 365.25).to_numpy(dtype=np.float64)
    bag_vals = s[bag_col].to_numpy(dtype=np.float64)
    bag_sd = float(np.std(bag_vals, ddof=1)) if len(bag_vals) > 1 else 5.0
    X = np.column_stack([
        bag_vals / 5.0,
        ((s["age"] - s["age"].mean()) / 5.0).to_numpy(dtype=np.float64),
        (s["sex"].astype(str).str.lower().isin(["male", "m", "1"])).astype(float).to_numpy(),
        ((s["bmi"] - s["bmi"].mean()) / 5.0).to_numpy(dtype=np.float64),
        np.log2(1.0 + np.maximum(s["ahi"].to_numpy(dtype=np.float64), 0.0)),
        s["has_baseline_cvd"].to_numpy(dtype=np.float64),
    ])
    res = fit_breslow_cox_matrix(time_yr, event, X, ["BAG (+5 yr)", "Age", "Male", "BMI", "log2(1+AHI)", "CVD"])
    if res is None:
        return np.nan, np.nan, np.nan
    tbl, _ = res
    beta_5 = float(tbl.loc[0, "beta"])
    hr_5 = float(np.exp(np.clip(beta_5, -25.0, 25.0)))
    hr_1sd = float(np.exp(np.clip(beta_5 * (bag_sd / 5.0), -25.0, 25.0)))
    return hr_5, hr_1sd, float(tbl.loc[0, "p_value"])


def compute_ancova_race_f_p(mesa_df: pd.DataFrame, bag_adj: np.ndarray) -> Tuple[float, float]:
    """Multivariable OLS ANCOVA F-test across racial/ethnic groups adjusted for age, sex, BMI, and AHI."""
    work = mesa_df.copy()
    work["bag_adj"] = bag_adj
    work["age_num"] = pd.to_numeric(work["age"], errors="coerce")
    work["bmi_num"] = pd.to_numeric(work["bmi"], errors="coerce")
    work["ahi_num"] = pd.to_numeric(work["ahi"], errors="coerce")
    work["is_male"] = (work["sex"].astype(str).str.lower().isin(["male", "m", "1"])).astype(float)
    work["race_str"] = work["race"].apply(format_mesa_race)

    work = work.dropna(subset=["bag_adj", "age_num", "bmi_num", "ahi_num"])
    work = work[work["race_str"] != "Other/Multiple"]
    races = sorted(work["race_str"].unique())
    if len(races) < 2 or len(work) <= (len(races) + 5):
        return np.nan, np.nan

    y = work["bag_adj"].to_numpy(dtype=np.float64)
    x_cov = np.column_stack([
        np.ones(len(work), dtype=np.float64),
        work["age_num"].to_numpy(dtype=np.float64),
        work["is_male"].to_numpy(dtype=np.float64),
        work["bmi_num"].to_numpy(dtype=np.float64),
        work["ahi_num"].to_numpy(dtype=np.float64),
    ])
    race_dummies = np.column_stack([(work["race_str"] == r).to_numpy(dtype=np.float64) for r in races[1:]])
    x_full = np.column_stack([x_cov, race_dummies])

    beta_red, _, rank_red, _ = np.linalg.lstsq(x_cov, y, rcond=None)
    beta_full, _, rank_full, _ = np.linalg.lstsq(x_full, y, rcond=None)
    rss_red = float(np.sum((y - x_cov @ beta_red) ** 2))
    rss_full = float(np.sum((y - x_full @ beta_full) ** 2))

    df_num = rank_full - rank_red
    df_den = len(y) - rank_full
    if df_num <= 0 or df_den <= 0 or rss_full <= 1e-12:
        return np.nan, np.nan
    f_stat = ((rss_red - rss_full) / df_num) / (rss_full / df_den)
    return float(f_stat), float(stats.f.sf(max(0.0, f_stat), df_num, df_den))


def fit_ols_with_se(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """OLS regression returning (beta, se, two_sided_p, r2)."""
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(1, len(y) - rank)
    s2 = float(np.sum(resid ** 2) / dof)
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    t_vals = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=dof)
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum(resid ** 2) / ss_tot) if ss_tot > 0 else np.nan
    return beta, se, p_vals, r2


def train_torch_model(
    model: nn.Module,
    label: str,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    va_ages: np.ndarray,
    device: torch.device,
    use_amp: bool,
    epochs: int,
    lr: float,
) -> Tuple[nn.Module, Dict[str, torch.Tensor], float]:
    """Generic AdamW + CosineAnnealing + Huber(delta=5.0) training loop with validation MAE checkpointing."""
    non_block = device.type == "cuda"
    n_params = count_trainable_params(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.HuberLoss(delta=5.0)
    scaler: Optional[torch.amp.GradScaler] = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

    best_val_mae = float("inf")
    best_state: Dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for batch in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            spec_t = batch["spec"].to(device, non_blocking=non_block)
            stage_t = batch["stage"].to(device, non_blocking=non_block)
            ev_t = batch["events"].to(device, non_blocking=non_block)
            mask_t = batch["pad_mask"].to(device, non_blocking=non_block)
            age_t = batch["age"].to(device, non_blocking=non_block)

            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda", enabled=True):
                    pred = model(spec_t, stage_t, ev_t, mask_t)
                    loss = criterion(pred, age_t)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(spec_t, stage_t, ev_t, mask_t)
                loss = criterion(pred, age_t)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        scheduler.step()
        va_preds = predict_transformer(model, va_loader, device)
        val_mae = float(np.mean(np.abs(va_preds - va_ages)))
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"    [{label}] Epoch {ep:02d}/{epochs:02d} | Val MAE: {val_mae:.3f} yr (Best: {best_val_mae:.3f} yr)")

    model.load_state_dict(best_state)
    print(f"  -> Finished [{label}] ({n_params:,} params) in {time.time() - t0:.1f}s | Best Val MAE = {best_val_mae:.3f} yr")
    return model, best_state, best_val_mae


def evaluate_variant_across_cohorts(
    variant_key: str,
    display_name: str,
    n_params: int,
    all_df: pd.DataFrame,
    all_preds: np.ndarray,
    tr_ids: set,
    va_ids: set,
    te_ids: set,
) -> Tuple[dict, np.ndarray, np.ndarray]:
    """Evaluate a model variant across SHHS1 test, unseen SHHS longitudinal/survival, MESA, and ABC."""
    va_mask = all_df["anon_id"].isin(va_ids).to_numpy()
    te_mask = all_df["anon_id"].isin(te_ids).to_numpy()

    alpha_val, beta_val = fit_frozen_age_bias(
        all_df.loc[va_mask, "age"].to_numpy(dtype=np.float64),
        all_preds[va_mask].astype(np.float64),
    )

    ages_all = all_df["age"].to_numpy(dtype=np.float64)
    bag_raw_all = all_preds.astype(np.float64) - ages_all
    bag_adj_all = bag_raw_all - (alpha_val * ages_all + beta_val)

    te_ages = ages_all[te_mask]
    te_preds = all_preds[te_mask].astype(np.float64)
    te_metrics = eval_regression_metrics(te_ages, te_preds)

    r_raw = (
        float(stats.pearsonr(bag_raw_all[te_mask], te_ages)[0])
        if (len(np.unique(te_ages)) > 1 and np.std(bag_raw_all[te_mask]) > 1e-6)
        else np.nan
    )
    r_adj = (
        float(stats.pearsonr(bag_adj_all[te_mask], te_ages)[0])
        if (len(np.unique(te_ages)) > 1 and np.std(bag_adj_all[te_mask]) > 1e-6)
        else np.nan
    )

    work_df = all_df.copy()
    work_df["pred_age"] = all_preds
    work_df["bag_adj"] = bag_adj_all

    unseen_shhs1 = work_df[
        (work_df["cohort"] == "SHHS")
        & (work_df["visit"] == "shhs1")
        & (~work_df["anon_id"].isin(tr_ids | va_ids))
    ].copy()
    cox_hr5, cox_hr1sd, cox_p = compute_cox_mortality_summary(unseen_shhs1, bag_col="bag_adj")

    # Multivariable OSA log2(1+AHI) slope adjusted for age, sex, BMI, baseline CVD
    osa_slope, osa_p = np.nan, np.nan
    s_osa = unseen_shhs1.dropna(subset=["bag_adj", "age", "bmi", "ahi", "has_baseline_cvd"]).copy()
    if len(s_osa) >= 20 and s_osa["ahi"].nunique() > 1:
        X_osa = np.column_stack([
            np.ones(len(s_osa)),
            np.log2(1.0 + np.maximum(s_osa["ahi"].to_numpy(dtype=np.float64), 0.0)),
            s_osa["age"].to_numpy(dtype=np.float64),
            (s_osa["sex"].astype(str).str.lower().isin(["male", "m", "1"])).astype(float).to_numpy(),
            s_osa["bmi"].to_numpy(dtype=np.float64),
            s_osa["has_baseline_cvd"].to_numpy(dtype=np.float64),
        ])
        b_o, _, p_o, _ = fit_ols_with_se(X_osa, s_osa["bag_adj"].to_numpy(dtype=np.float64))
        osa_slope, osa_p = float(b_o[1]), float(p_o[1])

    unseen_v1 = unseen_shhs1.set_index("anon_subject")
    v2 = work_df[(work_df["cohort"] == "SHHS") & (work_df["visit"] == "shhs2")].set_index("anon_subject")
    paired_unseen = unseen_v1.join(v2, lsuffix="_v1", rsuffix="_v2", how="inner").dropna(subset=["bag_adj_v1", "bag_adj_v2"])
    if len(paired_unseen) >= 3 and np.std(paired_unseen["bag_adj_v1"]) > 1e-6 and np.std(paired_unseen["bag_adj_v2"]) > 1e-6:
        long_r = float(stats.pearsonr(paired_unseen["bag_adj_v1"], paired_unseen["bag_adj_v2"])[0])
    else:
        long_r = np.nan

    mesa_mask = ((all_df["cohort"] == "MESA") & all_df["age"].notna()).to_numpy()
    if int(mesa_mask.sum()) >= 2:
        mesa_m = eval_regression_metrics(ages_all[mesa_mask], all_preds[mesa_mask].astype(np.float64))
        _, mesa_ancova_p = compute_ancova_race_f_p(all_df.loc[mesa_mask], bag_adj_all[mesa_mask])
    else:
        mesa_m = {"MAE": np.nan, "RMSE": np.nan, "Pearson_r": np.nan}
        mesa_ancova_p = np.nan

    abc_b = work_df[(work_df["cohort"] == "ABC") & (work_df["visit"] == "baseline")].set_index("anon_subject")
    abc_m = work_df[(work_df["cohort"] == "ABC") & (work_df["visit"] == "month09")].set_index("anon_subject")
    abc_p = abc_b.join(abc_m, lsuffix="_b", rsuffix="_m", how="inner").dropna(
        subset=["bag_adj_b", "bag_adj_m", "bmi_b", "bmi_m", "ahi_b", "ahi_m"]
    )
    if len(abc_p) >= 5:
        d_bag = abc_p["bag_adj_m"] - abc_p["bag_adj_b"]
        d_bmi = abc_p["bmi_m"] - abc_p["bmi_b"]
        d_ahi = abc_p["ahi_m"] - abc_p["ahi_b"]
        abc_rho_bmi = float(stats.spearmanr(d_bag, d_bmi)[0]) if (np.std(d_bag) > 1e-6 and np.std(d_bmi) > 1e-6) else np.nan
        abc_r_ahi = float(stats.pearsonr(d_bag, d_ahi)[0]) if (np.std(d_bag) > 1e-6 and np.std(d_ahi) > 1e-6) else np.nan
    else:
        abc_rho_bmi, abc_r_ahi = np.nan, np.nan

    summary = {
        "Variant_Key": variant_key,
        "Architecture_Configuration": display_name,
        "Trainable_Params": int(n_params),
        "SHHS1_Test_n": te_metrics["n"],
        "SHHS1_Test_MAE": te_metrics["MAE"],
        "SHHS1_Test_MedianAE": te_metrics["MedianAE"],
        "SHHS1_Test_RMSE": te_metrics["RMSE"],
        "SHHS1_Test_Pearson_r": te_metrics["Pearson_r"],
        "SHHS1_Test_R2": te_metrics["R2"],
        "Val_Bias_Slope_alpha": alpha_val,
        "Val_Bias_Intercept_beta": beta_val,
        "Test_AgeCorr_BAG_raw": r_raw,
        "Test_AgeCorr_BAG_adj": r_adj,
        "Unseen_OSA_Slope_per_log2AHI": osa_slope,
        "Unseen_OSA_Slope_p": osa_p,
        "SHHS_Unseen_5yr_Stability_r": long_r,
        "SHHS_Mortality_HR_per5yr": cox_hr5,
        "SHHS_Mortality_HR_per1SD": cox_hr1sd,
        "SHHS_Mortality_Cox_p": cox_p,
        "MESA_ZeroShot_MAE": mesa_m["MAE"],
        "MESA_ZeroShot_RMSE": mesa_m["RMSE"],
        "MESA_ZeroShot_Pearson_r": mesa_m["Pearson_r"],
        "MESA_4Ancestry_ANCOVA_p": mesa_ancova_p,
        "ABC_dBAG_vs_dBMI_Spearman": abc_rho_bmi,
        "ABC_dBAG_vs_dAHI_Pearson": abc_r_ahi,
    }
    return summary, np.abs(te_preds - te_ages), bag_adj_all


@torch.no_grad()
def profile_salience_pooling(
    sub_df: pd.DataFrame,
    cohort_tag: str,
    seq_dir: Path,
    full_model: nn.Module,
    wear_model: nn.Module,
    spec_mean: np.ndarray,
    spec_std: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, Optional[dict]]:
    """Extract length-normalized Salience Enrichment Ratios (SER_t = L_valid * alpha_t, uniform = 1.00x)."""
    loader = DataLoader(
        WholeNightSleepDataset(sub_df, seq_dir, spec_mean, spec_std, crop_mode="midpoint"),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    subj_records: List[dict] = []
    bins20_full = np.full((len(sub_df), 20), np.nan, dtype=np.float64)
    bins20_wear = np.full((len(sub_df), 20), np.nan, dtype=np.float64)
    exemplar: Optional[dict] = None
    meta_reset = sub_df.reset_index(drop=True)
    non_block = device.type == "cuda"

    for batch in loader:
        spec_t = batch["spec"].to(device, non_blocking=non_block)
        stage_t = batch["stage"].to(device, non_blocking=non_block)
        ev_t = batch["events"].to(device, non_blocking=non_block)
        mask_t = batch["pad_mask"].to(device, non_blocking=non_block)

        pred_f, w_f = full_model.forward_with_weights(spec_t, stage_t, ev_t, mask_t)
        pred_w, w_w = wear_model.forward_with_weights(spec_t, stage_t, ev_t, mask_t)

        w_f_np = w_f.float().cpu().numpy()
        w_w_np = w_w.float().cpu().numpy()
        stg_np = batch["stage"].numpy()
        ev_np = batch["events"].numpy()
        msk_np = batch["pad_mask"].numpy()
        spc_np = batch["spec"].numpy()
        idxs = batch["idx"].numpy()
        pf_np = pred_f.float().cpu().numpy()
        pw_np = pred_w.float().cpu().numpy()

        for bi, row_idx in enumerate(idxs):
            valid = ~msk_np[bi]
            L_val = int(valid.sum())
            if L_val < 20:
                continue

            wf = w_f_np[bi, valid].astype(np.float64)
            ww = w_w_np[bi, valid].astype(np.float64)
            wf = wf / max(wf.sum(), 1e-12)
            ww = ww / max(ww.sum(), 1e-12)
            ser_f = wf * L_val
            ser_w = ww * L_val

            stg = stg_np[bi, valid]
            ev = ev_np[bi, valid]
            has_perturbation = (ev[:, 0] > 0.0) | (ev[:, 1] > 0.0) | (ev[:, 2] > 0.0)

            mrow = meta_reset.iloc[int(row_idx)]
            rec = {
                "cohort_group": cohort_tag,
                "anon_id": mrow["anon_id"],
                "age": float(mrow["age"]) if pd.notna(mrow["age"]) else np.nan,
                "ahi": float(mrow["ahi"]) if pd.notna(mrow["ahi"]) else np.nan,
                "is_default_n2_only": int(mrow.get("is_default_n2_only", 0)),
                "valid_epochs": L_val,
                "pred_full": float(pf_np[bi]),
                "pred_wearable": float(pw_np[bi]),
                "epoch_concordance_r": (
                    float(stats.pearsonr(ser_f, ser_w)[0])
                    if (np.std(ser_f) > 1e-6 and np.std(ser_w) > 1e-6)
                    else np.nan
                ),
                "epoch_concordance_rho": (
                    float(stats.spearmanr(ser_f, ser_w)[0])
                    if (np.std(ser_f) > 1e-6 and np.std(ser_w) > 1e-6)
                    else np.nan
                ),
            }

            for scode, sname in STAGE_MAP.items():
                sm = stg == scode
                cnt = int(sm.sum())
                rec[f"time_pct_{sname}"] = 100.0 * cnt / L_val
                if cnt >= 1:
                    rec[f"SER_full_{sname}"] = float(ser_f[sm].mean())
                    rec[f"SER_wear_{sname}"] = float(ser_w[sm].mean())
                    rec[f"share_full_{sname}"] = float(100.0 * wf[sm].sum())
                    rec[f"share_wear_{sname}"] = float(100.0 * ww[sm].sum())
                else:
                    rec[f"SER_full_{sname}"] = np.nan
                    rec[f"SER_wear_{sname}"] = np.nan
                    rec[f"share_full_{sname}"] = 0.0
                    rec[f"share_wear_{sname}"] = 0.0

            sleep_only = (stg >= 1) & (stg <= 4)
            quiescent = sleep_only & (~has_perturbation)
            perturbed = sleep_only & has_perturbation
            rec["SER_full_QuiescentSleep"] = float(ser_f[quiescent].mean()) if quiescent.any() else np.nan
            rec["SER_full_EventPerturbed"] = float(ser_f[perturbed].mean()) if perturbed.any() else np.nan
            rec["SER_wear_QuiescentSleep"] = float(ser_w[quiescent].mean()) if quiescent.any() else np.nan
            rec["SER_wear_EventPerturbed"] = float(ser_w[perturbed].mean()) if perturbed.any() else np.nan

            q_edges = np.linspace(0, L_val, 5, dtype=int)
            for qi in range(4):
                sl = slice(q_edges[qi], q_edges[qi + 1])
                rec[f"SER_full_Q{qi + 1}"] = float(ser_f[sl].mean()) if q_edges[qi + 1] > q_edges[qi] else np.nan
                rec[f"SER_wear_Q{qi + 1}"] = float(ser_w[sl].mean()) if q_edges[qi + 1] > q_edges[qi] else np.nan

            b_edges = np.linspace(0, L_val, 21, dtype=int)
            for b20 in range(20):
                if b_edges[b20 + 1] > b_edges[b20]:
                    bins20_full[int(row_idx), b20] = float(ser_f[b_edges[b20] : b_edges[b20 + 1]].mean())
                    bins20_wear[int(row_idx), b20] = float(ser_w[b_edges[b20] : b_edges[b20 + 1]].mean())

            for hr in range(1, 9):
                h_lo, h_hi = (hr - 1) * 120, min(hr * 120, L_val)
                if h_hi > h_lo:
                    rec[f"SER_full_Hour{hr}"] = float(ser_f[h_lo:h_hi].mean())
                    rec[f"SER_wear_Hour{hr}"] = float(ser_w[h_lo:h_hi].mean())
                else:
                    rec[f"SER_full_Hour{hr}"] = np.nan
                    rec[f"SER_wear_Hour{hr}"] = np.nan

            if (
                exemplar is None
                and cohort_tag == "SHHS1_Healthy_Test"
                and (
                    (720 <= L_val <= 1050 and rec.get("time_pct_N3", 0.0) >= 12.0 and rec.get("time_pct_REM", 0.0) >= 15.0)
                    or len(meta_reset) < 30
                )
            ):
                raw_log_psd = spc_np[bi, valid] * spec_std[None, :] + spec_mean[None, :]
                exemplar = {
                    "age": np.array([round(float(rec["age"]), 1)], dtype=np.float32),
                    "pred_full": np.array([round(float(rec["pred_full"]), 1)], dtype=np.float32),
                    "pred_wear": np.array([round(float(rec["pred_wearable"]), 1)], dtype=np.float32),
                    "stages": stg.astype(np.int8),
                    "log_psd": raw_log_psd.astype(np.float32),
                    "ser_full": ser_f.astype(np.float32),
                    "ser_wear": ser_w.astype(np.float32),
                }

            subj_records.append(rec)

    return pd.DataFrame(subj_records), bins20_full, bins20_wear, exemplar


def summarize_stage_and_cycle_tables(subj_all: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate subject-level SER distributions into stage and night-cycle summary tables,
    including complete-5-stage Friedman chi^2 and one-sample Wilcoxon vs 1.00x uniform pooling."""
    stage_rows: List[dict] = []
    cycle_rows: List[dict] = []

    for ctag, g in subj_all.groupby("cohort_group", sort=False):
        for mkey, mlabel in [("full", "Full Tri-Modal Transformer"), ("wear", "Pure C4-M1 Wearable (No XML)")]:
            stage_cols = [f"SER_{mkey}_{s}" for s in STAGE_ORDER]
            complete_5 = g.dropna(subset=stage_cols)
            if len(complete_5) >= 5:
                fr_stat, fr_p = stats.friedmanchisquare(*[complete_5[c].to_numpy() for c in stage_cols])
                fr_n, fr_chi2, fr_pv = int(len(complete_5)), float(fr_stat), float(fr_p)
            else:
                fr_n, fr_chi2, fr_pv = int(len(complete_5)), np.nan, np.nan

            wake_vals = g[f"SER_{mkey}_Wake"].to_numpy(dtype=np.float64)
            for sname in STAGE_ORDER:
                sv = g[f"SER_{mkey}_{sname}"].dropna().to_numpy(dtype=np.float64)
                sh = g[f"share_{mkey}_{sname}"].dropna().to_numpy(dtype=np.float64)
                tp = g[f"time_pct_{sname}"].dropna().to_numpy(dtype=np.float64)

                pair_mask = np.isfinite(wake_vals) & np.isfinite(g[f"SER_{mkey}_{sname}"].to_numpy(dtype=np.float64))
                if sname != "Wake" and pair_mask.sum() >= 6:
                    diff_w = g[f"SER_{mkey}_{sname}"].to_numpy(dtype=np.float64)[pair_mask] - wake_vals[pair_mask]
                    p_vs_wake = float(stats.wilcoxon(diff_w).pvalue) if not np.allclose(diff_w, 0.0) else 1.0
                else:
                    p_vs_wake = np.nan

                if len(sv) >= 6 and not np.allclose(sv, 1.0):
                    p_vs_unif = float(stats.wilcoxon(sv - 1.0).pvalue)
                else:
                    p_vs_unif = np.nan

                stage_rows.append({
                    "Cohort": ctag,
                    "Model": mlabel,
                    "Sleep_Stage": sname,
                    "Subjects_With_Stage_n": int(len(sv)),
                    "Complete_5Stage_n": fr_n,
                    "Friedman_5Stage_Chi2": fr_chi2,
                    "Friedman_5Stage_p": fr_pv,
                    "Epoch_Time_Share_Pct_Mean": float(np.mean(tp)) if len(tp) else np.nan,
                    "Attention_Budget_Share_Pct_Mean": float(np.mean(sh)) if len(sh) else np.nan,
                    "SER_Mean": float(np.mean(sv)) if len(sv) else np.nan,
                    "SER_SD": float(np.std(sv, ddof=1)) if len(sv) > 1 else np.nan,
                    "SER_SEM": float(np.std(sv, ddof=1) / np.sqrt(len(sv))) if len(sv) > 1 else np.nan,
                    "SER_Median": float(np.median(sv)) if len(sv) else np.nan,
                    "SER_IQR_25": float(np.percentile(sv, 25)) if len(sv) else np.nan,
                    "SER_IQR_75": float(np.percentile(sv, 75)) if len(sv) else np.nan,
                    "Wilcoxon_p_vs_1x_Uniform": p_vs_unif,
                    "Wilcoxon_p_vs_Wake": p_vs_wake,
                })

            for qi, qlbl in enumerate(QUARTILE_LABELS, 1):
                qv = g[f"SER_{mkey}_Q{qi}"].dropna().to_numpy(dtype=np.float64)
                p_q_unif = float(stats.wilcoxon(qv - 1.0).pvalue) if (len(qv) >= 6 and not np.allclose(qv, 1.0)) else np.nan
                cycle_rows.append({
                    "Cohort": ctag,
                    "Model": mlabel,
                    "Temporal_Segment": qlbl,
                    "Segment_Type": "Ultradian_Quartile",
                    "n": int(len(qv)),
                    "SER_Mean": float(np.mean(qv)) if len(qv) else np.nan,
                    "SER_SD": float(np.std(qv, ddof=1)) if len(qv) > 1 else np.nan,
                    "SER_SEM": float(np.std(qv, ddof=1) / np.sqrt(len(qv))) if len(qv) > 1 else np.nan,
                    "SER_Median": float(np.median(qv)) if len(qv) else np.nan,
                    "Wilcoxon_p_vs_1x_Uniform": p_q_unif,
                })

            for hr in range(1, 8):
                hv = g[f"SER_{mkey}_Hour{hr}"].dropna().to_numpy(dtype=np.float64)
                if len(hv) >= 3:
                    cycle_rows.append({
                        "Cohort": ctag,
                        "Model": mlabel,
                        "Temporal_Segment": f"Clock Hour {hr} ({hr - 1}-{hr} h)",
                        "Segment_Type": "Clock_Hour",
                        "n": int(len(hv)),
                        "SER_Mean": float(np.mean(hv)),
                        "SER_SD": float(np.std(hv, ddof=1)) if len(hv) > 1 else np.nan,
                        "SER_SEM": float(np.std(hv, ddof=1) / np.sqrt(len(hv))) if len(hv) > 1 else np.nan,
                        "SER_Median": float(np.median(hv)),
                        "Wilcoxon_p_vs_1x_Uniform": np.nan,
                    })

            for etag, elbl in [("QuiescentSleep", "Event-Free Sleep Epochs"), ("EventPerturbed", "Apnea/Arousal-Perturbed Epochs")]:
                ev_v = g[f"SER_{mkey}_{etag}"].dropna().to_numpy(dtype=np.float64)
                if len(ev_v) >= 3:
                    cycle_rows.append({
                        "Cohort": ctag,
                        "Model": mlabel,
                        "Temporal_Segment": elbl,
                        "Segment_Type": "Micro_Event_State",
                        "n": int(len(ev_v)),
                        "SER_Mean": float(np.mean(ev_v)),
                        "SER_SD": float(np.std(ev_v, ddof=1)) if len(ev_v) > 1 else np.nan,
                        "SER_SEM": float(np.std(ev_v, ddof=1) / np.sqrt(len(ev_v))) if len(ev_v) > 1 else np.nan,
                        "SER_Median": float(np.median(ev_v)),
                        "Wilcoxon_p_vs_1x_Uniform": np.nan,
                    })

    return pd.DataFrame(stage_rows), pd.DataFrame(cycle_rows)


# ============================================================================
# EXPORT MANUSCRIPT TABLES & PEER-REVIEW SENSITIVITY AUDITS
# ============================================================================
def export_primary_clinical_and_sensitivity_tables(
    df: pd.DataFrame,
    gbdt: HistGradientBoostingRegressor,
    feat_cols: List[str],
    tr_ids: set,
    va_ids: set,
    te_ids: set,
    slope_gbdt: float,
    intercept_gbdt: float,
    res_dir: Path,
) -> None:
    """Export Table 1 and Extended Data Tables 2B, 3A-D, 4A-C directly from locked predictions."""
    # 1. Table 1 Cohort Demographics
    part_specs = [
        ("SHHS1 Lower-Risk Train (D_train)", df["split_role"] == "shhs1_healthy_train"),
        ("SHHS1 Lower-Risk Val (D_val)", df["split_role"] == "shhs1_healthy_val"),
        ("SHHS1 Lower-Risk Test (D_test)", df["split_role"] == "shhs1_healthy_test"),
        ("SHHS1 Unseen Clinical Exclusion Pool", (df["cohort"] == "SHHS") & (df["visit"] == "shhs1") & (df["split_role"] == "clinical_or_followup")),
        ("SHHS2 Follow-Up (+5.21 yr)", (df["cohort"] == "SHHS") & (df["visit"] == "shhs2")),
        ("MESA Exam 5 Pre-Staged Subset", df["cohort"] == "MESA"),
        ("ABC Trial Baseline", (df["cohort"] == "ABC") & (df["visit"] == "baseline")),
        ("ABC Trial Month 9 (Off-CPAP)", (df["cohort"] == "ABC") & (df["visit"] == "month09")),
        ("Total Harmonized Archive", pd.Series(True, index=df.index)),
    ]
    t1_rows = []
    for pname, pmask in part_specs:
        sub = df[pmask]
        if sub.empty:
            continue
        fem_pct = 100.0 * float((sub["sex"].astype(str).str.lower().isin(["female", "f", "2"])).mean())
        t1_rows.append({
            "Partition": pname,
            "n_nights": int(len(sub)),
            "unique_adults": int(sub["anon_subject"].nunique()),
            "age_mean": float(sub["age"].mean()),
            "age_sd": float(sub["age"].std(ddof=1)) if len(sub) > 1 else np.nan,
            "female_pct": fem_pct,
            "bmi_non_missing_n": int(sub["bmi"].notna().sum()),
            "bmi_mean": float(sub["bmi"].mean()),
            "bmi_sd": float(sub["bmi"].std(ddof=1)) if sub["bmi"].notna().sum() > 1 else np.nan,
            "ahi_mean": float(sub["ahi"].mean()),
            "ahi_sd": float(sub["ahi"].std(ddof=1)) if sub["ahi"].notna().sum() > 1 else np.nan,
            "tst_min_mean": float(sub["tst_minutes"].mean()),
            "tst_min_sd": float(sub["tst_minutes"].std(ddof=1)) if len(sub) > 1 else np.nan,
            "pred_age_mean": float(sub["pred_brain_age"].mean()),
            "pred_age_sd": float(sub["pred_brain_age"].std(ddof=1)) if len(sub) > 1 else np.nan,
            "BAG_adj_mean": float(sub["BAG_adj"].mean()),
            "BAG_adj_sd": float(sub["BAG_adj"].std(ddof=1)) if len(sub) > 1 else np.nan,
        })
    pd.DataFrame(t1_rows).to_csv(res_dir / "table1_cohort_demographics.csv", index=False)

    # 2. ED Table 2B: 15-repeat GBDT permutation attribution on D_test
    te_sc = df[df["split_role"] == "shhs1_healthy_test"].dropna(subset=["age"]).copy()
    if len(te_sc) >= 3 and len(feat_cols) >= 5:
        perm = permutation_importance(
            gbdt,
            te_sc[feat_cols].to_numpy(),
            te_sc["age"].to_numpy(),
            scoring="neg_mean_absolute_error",
            n_repeats=15,
            random_state=42,
        )
        unseen_pool = df[(df["cohort"] == "SHHS") & (df["visit"] == "shhs1") & (~df["anon_id"].isin(tr_ids | va_ids))]
        perm_rows = []
        for idx_f, fname in enumerate(feat_cols):
            sub_f = unseen_pool[[fname, "age", "BAG_adj"]].dropna()
            rho_age = float(stats.spearmanr(sub_f[fname], sub_f["age"])[0]) if (len(sub_f) >= 5 and sub_f[fname].nunique() > 1) else np.nan
            rho_bag = float(stats.spearmanr(sub_f[fname], sub_f["BAG_adj"])[0]) if (len(sub_f) >= 5 and sub_f[fname].nunique() > 1) else np.nan
            perm_rows.append({
                "feature": fname,
                "delta_MAE_mean": float(perm.importances_mean[idx_f]),
                "delta_MAE_sd": float(perm.importances_std[idx_f]),
                "spearman_rho_age": rho_age,
                "spearman_rho_BAG_adj": rho_bag,
            })
        pd.DataFrame(perm_rows).sort_values("delta_MAE_mean", ascending=False).to_csv(
            res_dir / "ed_table2b_gbdt_permutation_importance.csv", index=False
        )

    # 3. ED Table 3A: Sex, Decade, and Post-Hoc Octogenarian Tail Calibration on D_test
    if not te_sc.empty:
        cal_strata = [
            ("Female Reference Adults", te_sc["sex"].astype(str).str.lower().isin(["female", "f", "2"])),
            ("Male Reference Adults", te_sc["sex"].astype(str).str.lower().isin(["male", "m", "1"])),
            ("Middle-Aged (39-55 yr)", (te_sc["age"] >= 39) & (te_sc["age"] <= 55)),
            ("Center Age Bracket (56-70 yr)", (te_sc["age"] > 55) & (te_sc["age"] <= 70)),
            ("Older Bracket (71-90 yr)", te_sc["age"] > 70),
            ("Post-Hoc <65 yr", te_sc["age"] < 65),
            ("Post-Hoc 65-79 yr", (te_sc["age"] >= 65) & (te_sc["age"] < 80)),
            ("Octogenarian Tail (>=80 yr)", te_sc["age"] >= 80),
        ]
        cal_rows = []
        for sname, smask in cal_strata:
            sub = te_sc[smask]
            if sub.empty:
                continue
            gbdt_bag_raw = sub["pred_brain_age_gbdt"] - sub["age"]
            gbdt_bag_adj = gbdt_bag_raw - (slope_gbdt * sub["age"] + intercept_gbdt)
            cal_rows.append({
                "stratum": sname,
                "n": int(len(sub)),
                "age_mean": float(sub["age"].mean()),
                "age_sd": float(sub["age"].std(ddof=1)) if len(sub) > 1 else np.nan,
                "MAE_transformer": float(np.mean(np.abs(sub["pred_brain_age"] - sub["age"]))),
                "MAE_gbdt": float(np.mean(np.abs(sub["pred_brain_age_gbdt"] - sub["age"]))),
                "BAG_raw_signed_bias_mean": float(sub["BAG_raw"].mean()),
                "BAG_raw_sd": float(sub["BAG_raw"].std(ddof=1)) if len(sub) > 1 else np.nan,
                "BAG_adj_mean": float(sub["BAG_adj"].mean()),
                "BAG_adj_sd": float(sub["BAG_adj"].std(ddof=1)) if len(sub) > 1 else np.nan,
                "GBDT_BAG_adj_mean": float(gbdt_bag_adj.mean()),
            })
        pd.DataFrame(cal_rows).to_csv(res_dir / "ed_table3a_sex_and_age_tail_calibration.csv", index=False)

    # 4. ED Table 3B: Unseen SHHS1 Right-Open AHI Strata [0,5), [5,15), [15,30), >=30
    shhs1_eval = df[
        (df["cohort"] == "SHHS")
        & (df["visit"] == "shhs1")
        & (~df["anon_id"].isin(tr_ids | va_ids))
        & df["ahi"].notna()
        & df["BAG_adj"].notna()
    ].copy()
    if not shhs1_eval.empty:
        shhs1_eval["osa_group"] = pd.cut(
            shhs1_eval["ahi"],
            bins=[0.0, 5.0, 15.0, 30.0, 500.0],
            right=False,
            labels=["Normal ([0,5))", "Mild ([5,15))", "Moderate ([15,30))", "Severe (>=30)"],
        )
        osa_rows = []
        for gname, grp in shhs1_eval.groupby("osa_group", observed=False):
            if grp.empty:
                continue
            osa_rows.append({
                "osa_group": str(gname),
                "count": int(len(grp)),
                "age_mean": float(grp["age"].mean()),
                "ahi_mean": float(grp["ahi"].mean()),
                "BAG_raw_mean": float(grp["BAG_raw"].mean()),
                "mean": float(grp["BAG_adj"].mean()),
                "std": float(grp["BAG_adj"].std(ddof=1)) if len(grp) > 1 else np.nan,
                "median": float(grp["BAG_adj"].median()),
            })
        pd.DataFrame(osa_rows).to_csv(res_dir / "shhs1_osa_severity_gradient.csv", index=False)

    # 5. ED Table 3C: Paired 5.20-yr SHHS1-SHHS2 Longitudinal Consistency
    s1 = df[(df["cohort"] == "SHHS") & (df["visit"] == "shhs1")].set_index("anon_subject")
    s2 = df[(df["cohort"] == "SHHS") & (df["visit"] == "shhs2")].set_index("anon_subject")
    paired_shhs = s1.join(s2, lsuffix="_v1", rsuffix="_v2", how="inner")
    if not paired_shhs.empty and paired_shhs["age_v1"].notna().any():
        paired_shhs["delta_chron_age"] = paired_shhs["age_v2"] - paired_shhs["age_v1"]
        paired_shhs["delta_brain_age"] = paired_shhs["pred_brain_age_v2"] - paired_shhs["pred_brain_age_v1"]
        paired_shhs["delta_BAG_adj"] = paired_shhs["BAG_adj_v2"] - paired_shhs["BAG_adj_v1"]
        paired_shhs.to_csv(res_dir / "shhs_longitudinal_5yr_pairs.csv")

        long_rows = []
        for lname, lsub in [
            ("Strictly Unseen SHHS1-SHHS2 Pairs", paired_shhs[~paired_shhs["split_role_v1"].isin(["shhs1_healthy_train", "shhs1_healthy_val"])]),
            ("All Complete SHHS1-SHHS2 Pairs", paired_shhs),
        ]:
            vp = lsub.dropna(subset=["delta_chron_age", "delta_brain_age", "BAG_adj_v1", "BAG_adj_v2"])
            if len(vp) >= 3:
                rv, pv = stats.pearsonr(vp["BAG_adj_v1"], vp["BAG_adj_v2"])
                long_rows.append({
                    "sample": lname,
                    "n_pairs": int(len(vp)),
                    "delta_chron_age_mean": float(vp["delta_chron_age"].mean()),
                    "delta_chron_age_sd": float(vp["delta_chron_age"].std(ddof=1)),
                    "delta_pred_age_mean": float(vp["delta_brain_age"].mean()),
                    "delta_pred_age_sd": float(vp["delta_brain_age"].std(ddof=1)),
                    "delta_BAG_adj_mean": float(vp["delta_BAG_adj"].mean()),
                    "delta_BAG_adj_sd": float(vp["delta_BAG_adj"].std(ddof=1)),
                    "pct_abs_delta_gt_5yr": float(100.0 * np.mean(np.abs(vp["delta_BAG_adj"]) > 5.0)),
                    "visit1_visit2_pearson_r": float(rv),
                    "visit1_visit2_p": float(pv),
                })
        pd.DataFrame(long_rows).to_csv(res_dir / "ed_table3c_longitudinal_consistency.csv", index=False)

    # 6. ED Table 3D: Base vs Full Multivariable Cox All-Cause Mortality + 2-Yr Landmark + Default-N2 Exclusion
    unseen_cox = df[
        (df["cohort"] == "SHHS")
        & (df["visit"] == "shhs1")
        & (~df["anon_id"].isin(tr_ids | va_ids))
    ].dropna(subset=["censdate_days", "cvd_death", "age", "sex", "bmi", "ahi", "has_baseline_cvd", "BAG_adj"]).copy()
    unseen_cox = unseen_cox[unseen_cox["censdate_days"] > 0].copy()

    cox_export_rows = []
    if len(unseen_cox) >= 10:
        ev = (unseen_cox["cvd_death"] == 0).astype(int).to_numpy()
        t_yr = (unseen_cox["censdate_days"] / 365.25).to_numpy(dtype=np.float64)
        X_base = np.column_stack([
            ((unseen_cox["age"] - unseen_cox["age"].mean()) / 5.0).to_numpy(dtype=np.float64),
            (unseen_cox["sex"].astype(str).str.lower().isin(["male", "m", "1"])).astype(float).to_numpy(),
            ((unseen_cox["bmi"] - unseen_cox["bmi"].mean()) / 5.0).to_numpy(dtype=np.float64),
            np.log2(1.0 + np.maximum(unseen_cox["ahi"].to_numpy(dtype=np.float64), 0.0)),
            unseen_cox["has_baseline_cvd"].to_numpy(dtype=np.float64),
        ])
        base_res = fit_breslow_cox_matrix(t_yr, ev, X_base, ["Chron. Age (+5 yr)", "Male Sex", "BMI (+5 kg/m2)", "log2(1 + AHI)", "Baseline CVD"])
        if base_res is not None:
            btbl, _ = base_res
            btbl["model_spec"] = "Base_Clinical_Without_BAG"
            cox_export_rows.append(btbl)

        X_full = np.column_stack([(unseen_cox["BAG_adj"] / 5.0).to_numpy(dtype=np.float64), X_base])
        full_res = fit_breslow_cox_matrix(
            t_yr, ev, X_full,
            ["BAG_adj (+5 yr)", "Chron. Age (+5 yr)", "Male Sex", "BMI (+5 kg/m2)", "log2(1 + AHI)", "Baseline CVD"]
        )
        if full_res is not None:
            ftbl, _ = full_res
            ftbl["model_spec"] = "Primary_Full_Multivariable"
            cox_export_rows.append(ftbl)

        # Two-year (>= 2.0 yr) landmark sensitivity
        lm_mask = t_yr >= 2.0
        if int(lm_mask.sum()) >= 10 and int(ev[lm_mask].sum()) >= 3:
            lm_res = fit_breslow_cox_matrix(
                t_yr[lm_mask], ev[lm_mask], X_full[lm_mask],
                ["BAG_adj (+5 yr)", "Chron. Age (+5 yr)", "Male Sex", "BMI (+5 kg/m2)", "log2(1 + AHI)", "Baseline CVD"]
            )
            if lm_res is not None:
                lmtbl, _ = lm_res
                lmtbl["model_spec"] = "Landmark_2yr_Sensitivity"
                cox_export_rows.append(lmtbl)

        # Exclude legacy sleep/wake-only default-N2 nights
        nd_mask = (unseen_cox["is_default_n2_only"] == 0).to_numpy()
        if int(nd_mask.sum()) >= 10 and int(ev[nd_mask].sum()) >= 3:
            nd_res = fit_breslow_cox_matrix(
                t_yr[nd_mask], ev[nd_mask], X_full[nd_mask],
                ["BAG_adj (+5 yr)", "Chron. Age (+5 yr)", "Male Sex", "BMI (+5 kg/m2)", "log2(1 + AHI)", "Baseline CVD"]
            )
            if nd_res is not None:
                ndtbl, _ = nd_res
                ndtbl["model_spec"] = "Exclude_Default_N2_Sensitivity"
                cox_export_rows.append(ndtbl)

    if cox_export_rows:
        pd.concat(cox_export_rows, ignore_index=True).to_csv(res_dir / "ed_table3d_cox_mortality_models.csv", index=False)

    # 7. Legacy SHHS1 Default-N2 Summary Audit
    shhs1_all = df[(df["cohort"] == "SHHS") & (df["visit"] == "shhs1")]
    n_def_total = int(shhs1_all["is_default_n2_only"].sum())
    te_no_def = te_sc[te_sc["is_default_n2_only"] == 0]
    pd.DataFrame([{
        "shhs1_total_nights": int(len(shhs1_all)),
        "default_n2_flagged_nights": n_def_total,
        "default_n2_in_test": int(te_sc["is_default_n2_only"].sum()) if not te_sc.empty else 0,
        "test_MAE_all": float(np.mean(np.abs(te_sc["pred_brain_age"] - te_sc["age"]))) if not te_sc.empty else np.nan,
        "test_MAE_excl_default_n2": float(np.mean(np.abs(te_no_def["pred_brain_age"] - te_no_def["age"]))) if not te_no_def.empty else np.nan,
        "test_n_excl_default_n2": int(len(te_no_def)),
    }]).to_csv(res_dir / "sensitivity_default_n2_audit.csv", index=False)

    # 8. ED Table 4A: MESA Exam 5 Zero-Shot Subgroup Error & Calibration Audit
    mesa_sc = df[(df["cohort"] == "MESA") & df["age"].notna()].copy()
    if not mesa_sc.empty:
        mesa_sc["race_clean"] = mesa_sc["race"].apply(format_mesa_race)
        anc_f, anc_p = compute_ancova_race_f_p(mesa_sc, mesa_sc["BAG_adj"].to_numpy(dtype=np.float64))
        groups = [g for g in ["White", "Hispanic", "Black", "Chinese-American"] if g in set(mesa_sc["race_clean"])]
        kw_p = (
            float(stats.kruskal(*[mesa_sc.loc[mesa_sc["race_clean"] == g, "BAG_adj"].to_numpy() for g in groups]).pvalue)
            if len(groups) >= 2 and all((mesa_sc["race_clean"] == g).sum() >= 2 for g in groups)
            else np.nan
        )
        res_age_r, res_age_p = (
            stats.pearsonr(mesa_sc["age"], mesa_sc["BAG_adj"])
            if (len(mesa_sc) >= 4 and mesa_sc["age"].nunique() > 1 and mesa_sc["BAG_adj"].std() > 1e-6)
            else (np.nan, np.nan)
        )
        m_rows = []
        for gname, gsub in [(g, mesa_sc[mesa_sc["race_clean"] == g]) for g in groups] + [("Overall MESA Subset", mesa_sc)]:
            if gsub.empty:
                continue
            n_g = len(gsub)
            m_bag = float(gsub["BAG_adj"].mean())
            sd_bag = float(gsub["BAG_adj"].std(ddof=1)) if n_g > 1 else 0.0
            ci_half = float(stats.t.ppf(0.975, df=max(1, n_g - 1)) * sd_bag / np.sqrt(n_g)) if n_g > 1 else np.nan
            r_g = float(stats.pearsonr(gsub["age"], gsub["pred_brain_age"])[0]) if (n_g >= 3 and gsub["age"].nunique() > 1) else np.nan
            m_rows.append({
                "group": gname,
                "n": int(n_g),
                "age_mean": float(gsub["age"].mean()),
                "ahi_mean": float(gsub["ahi"].mean()),
                "MAE_transformer": float(np.mean(np.abs(gsub["pred_brain_age"] - gsub["age"]))),
                "MAE_gbdt": float(np.mean(np.abs(gsub["pred_brain_age_gbdt"] - gsub["age"]))),
                "signed_error_yr": float(np.mean(gsub["pred_brain_age"] - gsub["age"])),
                "pearson_r": r_g,
                "BAG_adj_mean": m_bag,
                "BAG_adj_sd": sd_bag,
                "BAG_adj_ci95_lo": m_bag - ci_half,
                "BAG_adj_ci95_hi": m_bag + ci_half,
                "kruskal_wallis_p": kw_p,
                "ancova_F": anc_f,
                "ancova_p": anc_p,
                "residual_age_r": float(res_age_r),
                "residual_age_p": float(res_age_p),
            })
        pd.DataFrame(m_rows).to_csv(res_dir / "mesa_multiethnic_stratification.csv", index=False)

    # 9. ED Table 4B-C: Randomized ABC Trial Assigned-Arm & Leave-One-Out Sensitivity Audit
    a_base = df[(df["cohort"] == "ABC") & (df["visit"] == "baseline")].set_index("anon_subject")
    a_m09 = df[(df["cohort"] == "ABC") & (df["visit"] == "month09")].set_index("anon_subject")
    paired_abc = a_base.join(a_m09, lsuffix="_base", rsuffix="_m09", how="inner")
    if not paired_abc.empty:
        paired_abc["delta_BAG_adj"] = paired_abc["BAG_adj_m09"] - paired_abc["BAG_adj_base"]
        paired_abc["delta_BMI"] = paired_abc["bmi_m09"] - paired_abc["bmi_base"]
        paired_abc["delta_AHI"] = paired_abc["ahi_m09"] - paired_abc["ahi_base"]
        paired_abc.to_csv(res_dir / "abc_rct_paired_9month_outcomes.csv")

        v_abc = paired_abc.dropna(subset=["delta_BAG_adj", "delta_BMI", "delta_AHI", "BAG_adj_base"]).copy()
        if len(v_abc) >= 6:
            arm1 = v_abc[v_abc["treatment_arm_base"].astype(str).isin(["1", "1.0"])]
            arm2 = v_abc[v_abc["treatment_arm_base"].astype(str).isin(["2", "2.0"])]
            welch_p = float(stats.ttest_ind(arm1["delta_BAG_adj"], arm2["delta_BAG_adj"], equal_var=False).pvalue) if (len(arm1) >= 2 and len(arm2) >= 2) else np.nan

            # Full paired sample OLS & Leave-One-Out (excluding single most negative delta_AHI point)
            X_abc = np.column_stack([
                np.ones(len(v_abc)),
                v_abc["delta_BMI"].to_numpy(dtype=np.float64),
                v_abc["delta_AHI"].to_numpy(dtype=np.float64) / 10.0,
            ])
            b_all, se_all, p_all, r2_all = fit_ols_with_se(X_abc, v_abc["delta_BAG_adj"].to_numpy(dtype=np.float64))

            min_idx = v_abc["delta_AHI"].idxmin()
            v_loo = v_abc.drop(index=min_idx)
            X_loo = np.column_stack([
                np.ones(len(v_loo)),
                v_loo["delta_BMI"].to_numpy(dtype=np.float64),
                v_loo["delta_AHI"].to_numpy(dtype=np.float64) / 10.0,
            ])
            b_loo, se_loo, p_loo, r2_loo = fit_ols_with_se(X_loo, v_loo["delta_BAG_adj"].to_numpy(dtype=np.float64))
            r_ahi_all, p_ahi_all = stats.pearsonr(v_abc["delta_AHI"], v_abc["delta_BAG_adj"])
            r_ahi_loo, p_ahi_loo = stats.pearsonr(v_loo["delta_AHI"], v_loo["delta_BAG_adj"])

            pd.DataFrame([
                {
                    "analysis": "All_Paired_Completers",
                    "n_pairs": int(len(v_abc)),
                    "assigned_LGB_n": int(len(arm1)),
                    "assigned_LGB_delta_BAG_mean": float(arm1["delta_BAG_adj"].mean()) if len(arm1) else np.nan,
                    "assigned_CPAP_n": int(len(arm2)),
                    "assigned_CPAP_delta_BAG_mean": float(arm2["delta_BAG_adj"].mean()) if len(arm2) else np.nan,
                    "between_arm_welch_p": welch_p,
                    "bivariate_pearson_r_dAHI": float(r_ahi_all),
                    "bivariate_pearson_p_dAHI": float(p_ahi_all),
                    "ols_slope_dBMI_per_kgm2": float(b_all[1]),
                    "ols_se_dBMI": float(se_all[1]),
                    "ols_p_dBMI": float(p_all[1]),
                    "ols_slope_dAHI_per_10evh": float(b_all[2]),
                    "ols_se_dAHI": float(se_all[2]),
                    "ols_p_dAHI": float(p_all[2]),
                    "ols_R2": r2_all,
                },
                {
                    "analysis": "Leave_One_Out_Excl_Extreme_dAHI",
                    "n_pairs": int(len(v_loo)),
                    "assigned_LGB_n": np.nan,
                    "assigned_LGB_delta_BAG_mean": np.nan,
                    "assigned_CPAP_n": np.nan,
                    "assigned_CPAP_delta_BAG_mean": np.nan,
                    "between_arm_welch_p": np.nan,
                    "bivariate_pearson_r_dAHI": float(r_ahi_loo),
                    "bivariate_pearson_p_dAHI": float(p_ahi_loo),
                    "ols_slope_dBMI_per_kgm2": float(b_loo[1]),
                    "ols_se_dBMI": float(se_loo[1]),
                    "ols_p_dBMI": float(p_loo[1]),
                    "ols_slope_dAHI_per_10evh": float(b_loo[2]),
                    "ols_se_dAHI": float(se_loo[2]),
                    "ols_p_dAHI": float(p_loo[2]),
                    "ols_R2": r2_loo,
                },
            ]).to_csv(res_dir / "ed_table4bc_abc_trial_audit.csv", index=False)


# ============================================================================
# MAIN PIPELINE (NATIVE 5-SEED REPRODUCIBILITY + FULL-TRAIN NORM + 5-SEED DEEP ENSEMBLE)
# ============================================================================
@torch.no_grad()
def predict_and_extract_test_ser(
    model: nn.Module,
    full_loader: DataLoader,
    te_mask: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, Dict[str, float]]:
    model.eval()
    preds = np.zeros(len(full_loader.dataset), dtype=np.float32)
    non_block = device.type == "cuda"
    ser_by_stage: Dict[str, List[float]] = {s: [] for s in STAGE_ORDER}
    share_n2_list: List[float] = []
    ser_q4_list: List[float] = []

    for batch in full_loader:
        spec_t = batch["spec"].to(device, non_blocking=non_block)
        stage_t = batch["stage"].to(device, non_blocking=non_block)
        ev_t = batch["events"].to(device, non_blocking=non_block)
        mask_t = batch["pad_mask"].to(device, non_blocking=non_block)
        out_p, out_w = model.forward_with_weights(spec_t, stage_t, ev_t, mask_t)
        idxs = batch["idx"].numpy()
        preds[idxs] = out_p.detach().float().cpu().numpy()

        in_te = te_mask[idxs]
        if np.any(in_te):
            w_np = out_w.detach().float().cpu().numpy()
            stg_np = batch["stage"].numpy()
            msk_np = batch["pad_mask"].numpy()
            for bi in np.where(in_te)[0]:
                valid = ~msk_np[bi]
                L_val = int(valid.sum())
                if L_val < 10:
                    continue
                wv = w_np[bi, valid].astype(np.float64)
                wv = wv / max(wv.sum(), 1e-12)
                ser = wv * L_val
                stg = stg_np[bi, valid]
                for scode, sname in STAGE_MAP.items():
                    sm = stg == scode
                    if np.any(sm):
                        ser_by_stage[sname].append(float(ser[sm].mean()))
                        if sname == "N2":
                            share_n2_list.append(float(100.0 * wv[sm].sum()))
                q_edges = np.linspace(0, L_val, 5, dtype=int)
                if q_edges[4] > q_edges[3]:
                    ser_q4_list.append(float(ser[q_edges[3] : q_edges[4]].mean()))

    ser_summary = {
        "Test_SER_Wake": float(np.mean(ser_by_stage["Wake"])) if ser_by_stage["Wake"] else np.nan,
        "Test_SER_N1": float(np.mean(ser_by_stage["N1"])) if ser_by_stage["N1"] else np.nan,
        "Test_SER_N2": float(np.mean(ser_by_stage["N2"])) if ser_by_stage["N2"] else np.nan,
        "Test_SER_N3": float(np.mean(ser_by_stage["N3"])) if ser_by_stage["N3"] else np.nan,
        "Test_SER_REM": float(np.mean(ser_by_stage["REM"])) if ser_by_stage["REM"] else np.nan,
        "Test_Share_N2_Pct": float(np.mean(share_n2_list)) if share_n2_list else np.nan,
        "Test_SER_Q4": float(np.mean(ser_q4_list)) if ser_q4_list else np.nan,
    }
    return preds, ser_summary


@torch.no_grad()
def profile_salience_pooling_multiseed(
    sub_df: pd.DataFrame,
    cohort_tag: str,
    seq_dir: Path,
    full_models: List[Tuple[int, nn.Module]],
    wear_models: List[Tuple[int, nn.Module]],
    spec_mean: np.ndarray,
    spec_std: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
    ram_cache: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[dict]]:
    """Extract length-normalized Salience Enrichment Ratios (SER_t = L_valid * alpha_t) across all K seeds
    and for the K-seed ensemble attention distribution."""
    loader = DataLoader(
        WholeNightSleepDataset(sub_df, seq_dir, spec_mean, spec_std, crop_mode="midpoint", ram_cache=ram_cache),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    k_seeds = len(full_models)
    n_subj = len(sub_df)
    subj_records: List[dict] = []
    bins20_full_seeds = np.full((k_seeds, n_subj, 20), np.nan, dtype=np.float64)
    bins20_wear_seeds = np.full((k_seeds, n_subj, 20), np.nan, dtype=np.float64)
    per_seed_stage = {ki: {"full": {s: [] for s in STAGE_ORDER}, "wear": {s: [] for s in STAGE_ORDER}} for ki in range(k_seeds)}
    per_seed_share = {ki: {"full": {s: [] for s in STAGE_ORDER}, "wear": {s: [] for s in STAGE_ORDER}} for ki in range(k_seeds)}
    per_seed_q = {ki: {"full": {q: [] for q in range(1, 5)}, "wear": {q: [] for q in range(1, 5)}} for ki in range(k_seeds)}
    per_seed_conc = {ki: [] for ki in range(k_seeds)}

    exemplar: Optional[dict] = None
    meta_reset = sub_df.reset_index(drop=True)
    non_block = device.type == "cuda"

    for batch in loader:
        spec_t = batch["spec"].to(device, non_blocking=non_block)
        stage_t = batch["stage"].to(device, non_blocking=non_block)
        ev_t = batch["events"].to(device, non_blocking=non_block)
        mask_t = batch["pad_mask"].to(device, non_blocking=non_block)

        wf_list, ww_list, pf_list, pw_list = [], [], [], []
        for (_sid_f, mf), (_sid_w, mw) in zip(full_models, wear_models):
            pf, wf = mf.forward_with_weights(spec_t, stage_t, ev_t, mask_t)
            pw, ww = mw.forward_with_weights(spec_t, stage_t, ev_t, mask_t)
            wf_list.append(wf.float().cpu().numpy())
            ww_list.append(ww.float().cpu().numpy())
            pf_list.append(pf.float().cpu().numpy())
            pw_list.append(pw.float().cpu().numpy())

        wf_stack = np.stack(wf_list, axis=0)
        ww_stack = np.stack(ww_list, axis=0)
        pf_np = np.mean(np.stack(pf_list, axis=0), axis=0)
        pw_np = np.mean(np.stack(pw_list, axis=0), axis=0)

        stg_np = batch["stage"].numpy()
        ev_np = batch["events"].numpy()
        msk_np = batch["pad_mask"].numpy()
        spc_np = batch["spec"].numpy()
        idxs = batch["idx"].numpy()

        for bi, row_idx in enumerate(idxs):
            r_i = int(row_idx)
            valid = ~msk_np[bi]
            L_val = int(valid.sum())
            if L_val < 12:
                continue

            stg = stg_np[bi, valid]
            ev = ev_np[bi, valid]
            has_perturbation = (ev[:, 0] > 0.0) | (ev[:, 1] > 0.0) | (ev[:, 2] > 0.0)
            q_edges = np.linspace(0, L_val, 5, dtype=int)
            b_edges = np.linspace(0, L_val, 21, dtype=int)

            wf_k_norm, ww_k_norm = [], []
            for ki in range(k_seeds):
                wfk = wf_stack[ki, bi, valid].astype(np.float64)
                wwk = ww_stack[ki, bi, valid].astype(np.float64)
                wfk = wfk / max(wfk.sum(), 1e-12)
                wwk = wwk / max(wwk.sum(), 1e-12)
                sfk = wfk * L_val
                swk = wwk * L_val
                wf_k_norm.append(wfk)
                ww_k_norm.append(wwk)
                if np.std(sfk) > 1e-6 and np.std(swk) > 1e-6:
                    per_seed_conc[ki].append(float(stats.pearsonr(sfk, swk)[0]))
                for scode, sname in STAGE_MAP.items():
                    sm = stg == scode
                    if np.any(sm):
                        per_seed_stage[ki]["full"][sname].append(float(sfk[sm].mean()))
                        per_seed_stage[ki]["wear"][sname].append(float(swk[sm].mean()))
                        per_seed_share[ki]["full"][sname].append(float(100.0 * wfk[sm].sum()))
                        per_seed_share[ki]["wear"][sname].append(float(100.0 * wwk[sm].sum()))
                    else:
                        per_seed_share[ki]["full"][sname].append(0.0)
                        per_seed_share[ki]["wear"][sname].append(0.0)
                for qi in range(4):
                    if q_edges[qi + 1] > q_edges[qi]:
                        sl = slice(q_edges[qi], q_edges[qi + 1])
                        per_seed_q[ki]["full"][qi + 1].append(float(sfk[sl].mean()))
                        per_seed_q[ki]["wear"][qi + 1].append(float(swk[sl].mean()))
                for b20 in range(20):
                    if b_edges[b20 + 1] > b_edges[b20]:
                        bins20_full_seeds[ki, r_i, b20] = float(sfk[b_edges[b20] : b_edges[b20 + 1]].mean())
                        bins20_wear_seeds[ki, r_i, b20] = float(swk[b_edges[b20] : b_edges[b20 + 1]].mean())

            wf = np.mean(np.stack(wf_k_norm, axis=0), axis=0)
            ww = np.mean(np.stack(ww_k_norm, axis=0), axis=0)
            wf = wf / max(wf.sum(), 1e-12)
            ww = ww / max(ww.sum(), 1e-12)
            ser_f = wf * L_val
            ser_w = ww * L_val

            mrow = meta_reset.iloc[r_i]
            rec = {
                "cohort_group": cohort_tag,
                "anon_id": mrow["anon_id"],
                "age": float(mrow["age"]) if pd.notna(mrow["age"]) else np.nan,
                "ahi": float(mrow["ahi"]) if pd.notna(mrow["ahi"]) else np.nan,
                "is_default_n2_only": int(mrow.get("is_default_n2_only", 0)),
                "valid_epochs": L_val,
                "num_seeds_ensembled": k_seeds,
                "pred_full": float(pf_np[bi]),
                "pred_wearable": float(pw_np[bi]),
                "epoch_concordance_r": (
                    float(stats.pearsonr(ser_f, ser_w)[0])
                    if (np.std(ser_f) > 1e-6 and np.std(ser_w) > 1e-6)
                    else np.nan
                ),
                "epoch_concordance_rho": (
                    float(stats.spearmanr(ser_f, ser_w)[0])
                    if (np.std(ser_f) > 1e-6 and np.std(ser_w) > 1e-6)
                    else np.nan
                ),
            }
            for scode, sname in STAGE_MAP.items():
                sm = stg == scode
                cnt = int(sm.sum())
                rec[f"time_pct_{sname}"] = 100.0 * cnt / L_val
                if cnt >= 1:
                    rec[f"SER_full_{sname}"] = float(ser_f[sm].mean())
                    rec[f"SER_wear_{sname}"] = float(ser_w[sm].mean())
                    rec[f"share_full_{sname}"] = float(100.0 * wf[sm].sum())
                    rec[f"share_wear_{sname}"] = float(100.0 * ww[sm].sum())
                else:
                    rec[f"SER_full_{sname}"] = np.nan
                    rec[f"SER_wear_{sname}"] = np.nan
                    rec[f"share_full_{sname}"] = 0.0
                    rec[f"share_wear_{sname}"] = 0.0

            sleep_only = (stg >= 1) & (stg <= 4)
            quiescent = sleep_only & (~has_perturbation)
            perturbed = sleep_only & has_perturbation
            rec["SER_full_QuiescentSleep"] = float(ser_f[quiescent].mean()) if quiescent.any() else np.nan
            rec["SER_full_EventPerturbed"] = float(ser_f[perturbed].mean()) if perturbed.any() else np.nan
            rec["SER_wear_QuiescentSleep"] = float(ser_w[quiescent].mean()) if quiescent.any() else np.nan
            rec["SER_wear_EventPerturbed"] = float(ser_w[perturbed].mean()) if perturbed.any() else np.nan

            for qi in range(4):
                sl = slice(q_edges[qi], q_edges[qi + 1])
                rec[f"SER_full_Q{qi + 1}"] = float(ser_f[sl].mean()) if q_edges[qi + 1] > q_edges[qi] else np.nan
                rec[f"SER_wear_Q{qi + 1}"] = float(ser_w[sl].mean()) if q_edges[qi + 1] > q_edges[qi] else np.nan

            for hr in range(1, 9):
                h_lo, h_hi = (hr - 1) * 120, min(hr * 120, L_val)
                if h_hi > h_lo:
                    rec[f"SER_full_Hour{hr}"] = float(ser_f[h_lo:h_hi].mean())
                    rec[f"SER_wear_Hour{hr}"] = float(ser_w[h_lo:h_hi].mean())
                else:
                    rec[f"SER_full_Hour{hr}"] = np.nan
                    rec[f"SER_wear_Hour{hr}"] = np.nan

            if (
                exemplar is None
                and cohort_tag == "SHHS1_Healthy_Test"
                and (
                    (720 <= L_val <= 1050 and rec.get("time_pct_N3", 0.0) >= 12.0 and rec.get("time_pct_REM", 0.0) >= 15.0)
                    or len(meta_reset) < 40
                )
            ):
                raw_log_psd = spc_np[bi, valid] * spec_std[None, :] + spec_mean[None, :]
                exemplar = {
                    "age": np.array([round(float(rec["age"]), 1)], dtype=np.float32),
                    "pred_full": np.array([round(float(rec["pred_full"]), 1)], dtype=np.float32),
                    "pred_wear": np.array([round(float(rec["pred_wearable"]), 1)], dtype=np.float32),
                    "stages": stg.astype(np.int8),
                    "log_psd": raw_log_psd.astype(np.float32),
                    "ser_full": ser_f.astype(np.float32),
                    "ser_wear": ser_w.astype(np.float32),
                }
            subj_records.append(rec)

    seed_rows: List[dict] = []
    for ki, (sid, _) in enumerate(full_models):
        for mkey, mlbl in [("full", "Full Tri-Modal Transformer"), ("wear", "Pure C4-M1 Wearable (No XML)")]:
            srow: dict = {
                "Cohort": cohort_tag,
                "Seed": sid,
                "Model": mlbl,
                "Epoch_Concordance_r_Mean": float(np.mean(per_seed_conc[ki])) if per_seed_conc[ki] else np.nan,
            }
            for st in STAGE_ORDER:
                vs = per_seed_stage[ki][mkey][st]
                shs = per_seed_share[ki][mkey][st]
                srow[f"SER_{st}_Mean"] = float(np.mean(vs)) if vs else np.nan
                srow[f"Share_{st}_Pct"] = float(np.mean(shs)) if shs else np.nan
            for qi in range(1, 5):
                vq = per_seed_q[ki][mkey][qi]
                srow[f"SER_Q{qi}_Mean"] = float(np.mean(vq)) if vq else np.nan
            seed_rows.append(srow)

    b20_full_ens = np.nanmean(bins20_full_seeds, axis=0)
    b20_wear_ens = np.nanmean(bins20_wear_seeds, axis=0)
    b20_full_by_seed = np.nanmean(bins20_full_seeds, axis=1)
    b20_wear_by_seed = np.nanmean(bins20_wear_seeds, axis=1)
    return (
        pd.DataFrame(subj_records),
        pd.DataFrame(seed_rows),
        b20_full_ens,
        b20_wear_ens,
        b20_full_by_seed,
        b20_wear_by_seed,
        exemplar,
    )


def export_multiseed_comparison_tables(
    per_seed_df: pd.DataFrame,
    ens_df: pd.DataFrame,
    ens_preds_by_key: Dict[str, np.ndarray],
    df: pd.DataFrame,
    te_mask: np.ndarray,
    seeds: List[int],
    res_dir: Path,
) -> pd.DataFrame:
    short_map = {
        "primary_locked_trimodal": "Primary (Step 2)",
        "0_tabular_gbdt_40feat": "V0: 40-Feat GBDT",
        "1_pure_c4m1_wearable": "V1: Spectra-Only",
        "2_bimodal_spec_stage": "V2: Spec + Stage",
        "3_no_local_conv1d": "V3: w/o Conv1D",
        "4_no_positional_enc": "V4: w/o PosEnc",
        "5_no_self_attention": "V5: w/o Self-Attn",
        "6_masked_mean_pooling": "V6: Mean Pool",
        "7_full_trimodal_salience": "V7: Full Salience",
    }
    metric_cols = [
        "SHHS1_Test_MAE", "SHHS1_Test_MedianAE", "SHHS1_Test_RMSE", "SHHS1_Test_Pearson_r",
        "Val_Bias_Slope_alpha", "Unseen_OSA_Slope_per_log2AHI", "SHHS_Unseen_5yr_Stability_r",
        "SHHS_Mortality_HR_per5yr", "SHHS_Mortality_HR_per1SD", "MESA_ZeroShot_MAE",
        "MESA_ZeroShot_Pearson_r", "MESA_4Ancestry_ANCOVA_p", "ABC_dBAG_vs_dBMI_Spearman",
        "ABC_dBAG_vs_dAHI_Pearson", "Test_SER_Wake", "Test_SER_N2", "Test_SER_REM",
        "Test_Share_N2_Pct", "Test_SER_Q4",
    ]
    ens_by_key = ens_df.set_index("Variant_Key").to_dict("index") if not ens_df.empty else {}
    summary_rows, comp_rows = [], []

    for vk in per_seed_df["Variant_Key"].drop_duplicates().tolist():
        sub = per_seed_df[per_seed_df["Variant_Key"] == vk].copy()
        k_n = len(sub)
        t_crit = float(stats.t.ppf(0.975, df=max(1, k_n - 1))) if k_n > 1 else 0.0
        cox_sig_rate = (
            float(100.0 * np.mean(sub["SHHS_Mortality_Cox_p"].dropna() <= 0.05))
            if sub["SHHS_Mortality_Cox_p"].notna().any()
            else np.nan
        )
        r_sum: dict = {
            "Variant_Key": vk,
            "Short_Label": short_map.get(vk, vk),
            "Architecture_Configuration": str(sub["Architecture_Configuration"].iloc[0]),
            "Num_Seeds": k_n,
            "Trainable_Params": int(sub["Trainable_Params"].iloc[0]),
            "Cox_p_lt_0.05_Rate_Pct": cox_sig_rate,
        }
        for mc in metric_cols:
            vals = sub[mc].dropna().to_numpy(dtype=np.float64) if mc in sub.columns else np.array([])
            if len(vals) == 0:
                for suf in ["Mean", "SD", "CI95_lo", "CI95_hi", "Median", "Min", "Max"]:
                    r_sum[f"{mc}_{suf}"] = np.nan
            else:
                mv = float(np.mean(vals))
                sdv = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                cih = t_crit * sdv / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
                r_sum[f"{mc}_Mean"] = mv
                r_sum[f"{mc}_SD"] = sdv
                r_sum[f"{mc}_CI95_lo"] = mv - cih
                r_sum[f"{mc}_CI95_hi"] = mv + cih
                r_sum[f"{mc}_Median"] = float(np.median(vals))
                r_sum[f"{mc}_Min"] = float(np.min(vals))
                r_sum[f"{mc}_Max"] = float(np.max(vals))
        summary_rows.append(r_sum)

        s0 = sub[sub["Seed"] == str(seeds[0])]
        s0_r = s0.iloc[0].to_dict() if not s0.empty else {}
        er = ens_by_key.get(vk, {})
        comp_rows.append({
            "Variant_Key": vk,
            "Short_Label": short_map.get(vk, vk),
            "Seed0_ID": seeds[0],
            "Seed0_SHHS1_MAE": s0_r.get("SHHS1_Test_MAE", np.nan),
            "MultiSeed_SHHS1_MAE_Mean": r_sum["SHHS1_Test_MAE_Mean"],
            "MultiSeed_SHHS1_MAE_SD": r_sum["SHHS1_Test_MAE_SD"],
            "Ensemble_SHHS1_MAE": er.get("SHHS1_Test_MAE", np.nan),
            "Seed0_MESA_MAE": s0_r.get("MESA_ZeroShot_MAE", np.nan),
            "MultiSeed_MESA_MAE_Mean": r_sum["MESA_ZeroShot_MAE_Mean"],
            "MultiSeed_MESA_MAE_SD": r_sum["MESA_ZeroShot_MAE_SD"],
            "Ensemble_MESA_MAE": er.get("MESA_ZeroShot_MAE", np.nan),
            "Seed0_5yr_Rank_r": s0_r.get("SHHS_Unseen_5yr_Stability_r", np.nan),
            "MultiSeed_5yr_Rank_r_Mean": r_sum["SHHS_Unseen_5yr_Stability_r_Mean"],
            "MultiSeed_5yr_Rank_r_SD": r_sum["SHHS_Unseen_5yr_Stability_r_SD"],
            "Ensemble_5yr_Rank_r": er.get("SHHS_Unseen_5yr_Stability_r", np.nan),
            "Seed0_Cox_HR_per5yr": s0_r.get("SHHS_Mortality_HR_per5yr", np.nan),
            "MultiSeed_Cox_HR_Mean": r_sum["SHHS_Mortality_HR_per5yr_Mean"],
            "MultiSeed_Cox_HR_SD": r_sum["SHHS_Mortality_HR_per5yr_SD"],
            "Ensemble_Cox_HR_per5yr": er.get("SHHS_Mortality_HR_per5yr", np.nan),
            "Ensemble_Cox_p": er.get("SHHS_Mortality_Cox_p", np.nan),
            "MultiSeed_Cox_Sig_Pct": cox_sig_rate,
        })

    sum_df = pd.DataFrame(summary_rows)
    comp_df = pd.DataFrame(comp_rows)
    sum_df.to_csv(res_dir / "multiseed_summary_mean_sd_ci95.csv", index=False)
    comp_df.to_csv(res_dir / "multiseed_ensemble_vs_seed42_comparison.csv", index=False)

    # Pairwise statistical tests across matched seeds and ensemble subjects
    pairs = [
        ("primary_locked_trimodal", "0_tabular_gbdt_40feat", "Primary Locked Transformer vs V0 40-Feature GBDT"),
        ("7_full_trimodal_salience", "1_pure_c4m1_wearable", "V7 Full Tri-Modal vs V1 Spectra-Only C4-M1"),
        ("2_bimodal_spec_stage", "1_pure_c4m1_wearable", "V2 Bi-Modal (Spec+Stage) vs V1 Spectra-Only"),
        ("7_full_trimodal_salience", "6_masked_mean_pooling", "V7 Salience Gate vs V6 Uniform Mean Pool"),
        ("7_full_trimodal_salience", "3_no_local_conv1d", "V7 Full Tri-Modal vs V3 w/o Conv1D Stem"),
        ("7_full_trimodal_salience", "5_no_self_attention", "V7 Full Tri-Modal vs V5 w/o Self-Attention"),
    ]
    ages_te = df.loc[te_mask, "age"].to_numpy(dtype=np.float64)
    pw_rows = []
    for ka, kb, desc in pairs:
        sa = per_seed_df[per_seed_df["Variant_Key"] == ka].set_index("Seed")
        sb = per_seed_df[per_seed_df["Variant_Key"] == kb].set_index("Seed")
        c_seeds = [s for s in sa.index if s in sb.index]
        if not c_seeds:
            continue
        pr: dict = {"Contrast": desc, "Model_A": ka, "Model_B": kb, "Matched_Seeds_K": len(c_seeds)}
        for mc in ["SHHS1_Test_MAE", "MESA_ZeroShot_MAE", "SHHS_Unseen_5yr_Stability_r", "SHHS_Mortality_HR_per5yr"]:
            va = sa.loc[c_seeds, mc].to_numpy(dtype=np.float64)
            vb = sb.loc[c_seeds, mc].to_numpy(dtype=np.float64)
            v_ok = np.isfinite(va) & np.isfinite(vb)
            if v_ok.sum() >= 2:
                d = va[v_ok] - vb[v_ok]
                pr[f"SeedMeanDiff_{mc}"] = float(np.mean(d))
                pr[f"SeedSDDiff_{mc}"] = float(np.std(d, ddof=1))
                pr[f"SeedPaired_t_p_{mc}"] = 1.0 if np.allclose(d, 0.0) else float(stats.ttest_rel(va[v_ok], vb[v_ok]).pvalue)
            else:
                pr[f"SeedMeanDiff_{mc}"] = np.nan
                pr[f"SeedSDDiff_{mc}"] = np.nan
                pr[f"SeedPaired_t_p_{mc}"] = np.nan
        if ka in ens_preds_by_key and kb in ens_preds_by_key:
            pa = ens_preds_by_key[ka][te_mask].astype(np.float64)
            pb = ens_preds_by_key[kb][te_mask].astype(np.float64)
            ea, eb = np.abs(pa - ages_te), np.abs(pb - ages_te)
            ed = ea - eb
            pr["Ensemble_Test_Delta_MAE"] = float(np.mean(ed))
            pr["Ensemble_Subject_Paired_t_p"] = 1.0 if np.allclose(ed, 0.0) else float(stats.ttest_rel(ea, eb).pvalue)
            pdiff = pa - pb
            bias = float(np.mean(pdiff))
            sdp = float(np.std(pdiff, ddof=1)) if len(pdiff) > 1 else 0.0
            pr["Ensemble_Mean_Abs_Pred_Diff_yr"] = float(np.mean(np.abs(pdiff)))
            pr["Ensemble_BlandAltman_Bias_yr"] = bias
            pr["Ensemble_BlandAltman_LoA95_lo"] = bias - 1.96 * sdp
            pr["Ensemble_BlandAltman_LoA95_hi"] = bias + 1.96 * sdp
        pw_rows.append(pr)
    if pw_rows:
        pd.DataFrame(pw_rows).to_csv(res_dir / "multiseed_pairwise_statistical_tests.csv", index=False)

    tex_lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        rf"\caption{{\textbf{{Multi-seed reproducibility ($\mathrm{{Mean}} \pm \mathrm{{SD}}$ across $K = {len(seeds)}$ independent seeds) and $K$-seed deep ensemble performance across cohorts.}}}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l c c c c c c}",
        r"\toprule",
        r"\textbf{Model / Ablation Variant} & \textbf{SHHS1 Test MAE (Ens.)} & \textbf{MESA Subset MAE (Ens.)} & \textbf{Unseen 5.2-yr Rank $r$ (Ens.)} & \textbf{Cox HR per $+5\text{ yr}$ (Ens.)} & \textbf{Stage N2 $\mathrm{SER}$} & \textbf{Wake / REM $\mathrm{SER}$} \\",
        r"\midrule",
    ]
    for sr, cr in zip(summary_rows, comp_rows):
        n2_s = f"${sr['Test_SER_N2_Mean']:.2f} \\pm {sr['Test_SER_N2_SD']:.2f}\\times$" if np.isfinite(sr["Test_SER_N2_Mean"]) else "--"
        wr_s = (
            f"${sr['Test_SER_Wake_Mean']:.2f} / {sr['Test_SER_REM_Mean']:.2f}\\times$"
            if (np.isfinite(sr["Test_SER_Wake_Mean"]) and np.isfinite(sr["Test_SER_REM_Mean"]))
            else "--"
        )
        tex_lines.append(
            f"{sr['Short_Label']} & "
            f"${sr['SHHS1_Test_MAE_Mean']:.2f} \\pm {sr['SHHS1_Test_MAE_SD']:.2f}$ ({cr['Ensemble_SHHS1_MAE']:.2f}) & "
            f"${sr['MESA_ZeroShot_MAE_Mean']:.2f} \\pm {sr['MESA_ZeroShot_MAE_SD']:.2f}$ ({cr['Ensemble_MESA_MAE']:.2f}) & "
            f"${sr['SHHS_Unseen_5yr_Stability_r_Mean']:.3f} \\pm {sr['SHHS_Unseen_5yr_Stability_r_SD']:.3f}$ ({cr['Ensemble_5yr_Rank_r']:.3f}) & "
            f"${sr['SHHS_Mortality_HR_per5yr_Mean']:.3f} \\pm {sr['SHHS_Mortality_HR_per5yr_SD']:.3f}$ ({cr['Ensemble_Cox_HR_per5yr']:.3f}) & "
            f"{n2_s} & {wr_s} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (res_dir / "multiseed_latex_summary_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    return sum_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 2 (100% Local Hard-Drive): Unified 5-Seed Reproducibility, Full-Train Spectral Normalization, 5-Seed Deep Ensemble, V0-V7 Ablations & Salience SER Engine."
    )
    parser.add_argument("--data-dir", type=str, default="", help="Path to local processed_brain_age/ folder from Step 1")
    parser.add_argument("--results-dir", type=str, default="", help="Path to local output results_brain_age/ folder")
    parser.add_argument("--num-seeds", type=int, default=5, help="Number of independent random seeds (default: 5 -> [42, 101, 202, 303, 404])")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Optional explicit list of random seeds (overrides --num-seeds)")
    parser.add_argument("--seed", type=int, default=42, help="Reference split seed for person-disjoint 70/15/15 normative split (default: 42)")
    parser.add_argument("--norm-scope", type=str, default="full_train", choices=["full_train", "sample500"], help="Spectral standardization scope: 'full_train' (all D_train nights, default) or 'sample500'")
    parser.add_argument("--epochs", type=int, default=35, help="Training epochs for neural sequence models per seed (default: 35)")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Peak AdamW learning rate (default: 1e-3)")
    parser.add_argument("--max-epochs-night", type=int, default=1200, help="Whole-night 30s epoch window length (default: 1200 = 10.0 hr)")
    parser.add_argument("--no-preload-ram", action="store_true", help="Stream .npz files from disk instead of preloading into RAM")
    parser.add_argument("--resume", action="store_true", help="Resume from cached per-(variant, seed) runs in <results-dir>/multiseed_cache/")
    parser.add_argument(
        "--ablation-mode",
        type=str,
        default="full",
        choices=["full", "core"],
        help="'full' trains all 8 variants V0..V7 (default); 'core' trains V0, V1, V2, V6, V7",
    )
    args = parser.parse_args()

    global MAX_EPOCHS_NIGHT
    MAX_EPOCHS_NIGHT = int(args.max_epochs_night)

    if args.seeds and len(args.seeds) > 0:
        seeds = list(dict.fromkeys(args.seeds))
    else:
        if args.num_seeds <= len(DEFAULT_10_SEEDS):
            seeds = DEFAULT_10_SEEDS[: max(1, args.num_seeds)]
        else:
            seeds = DEFAULT_10_SEEDS + [1000 + 101 * i for i in range(args.num_seeds - len(DEFAULT_10_SEEDS))]

    t_start = time.time()
    set_deterministic_seed(args.seed)
    data_dir = resolve_local_data_dir(args.data_dir)
    res_dir = resolve_local_results_dir(args.results_dir, data_dir)
    cache_dir = res_dir / "multiseed_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device, use_amp = select_local_device()
    non_block = device.type == "cuda"

    print("[STEP 2 - UNIFIED LOCAL MULTI-SEED & DEEP ENSEMBLE COMPUTATION]")
    print(f"  - Reading local sequences from : {data_dir}")
    print(f"  - Saving local results to      : {res_dir}")
    print(f"  - Local compute accelerator    : {device} (AMP={use_amp})")
    print(f"  - Independent random seeds ({len(seeds)}): {seeds} | Split seed={args.seed} | Norm={args.norm_scope}")

    df = pd.read_csv(data_dir / "harmonized_brain_age_features.csv")
    df = ensure_default_n2_flag(df)
    seq_dir = data_dir / "sequences"
    ram_cache = None if args.no_preload_ram else preload_all_sequences_to_ram(df, seq_dir)

    # ------------------------------------------------------------------------
    # STAGE 1: Lower-Risk SHHS1 Reference Split & Full-Train Normalization
    # ------------------------------------------------------------------------
    tr_df, va_df, te_df = split_lower_risk_shhs1_reference(df, seed=args.seed)
    tr_ids, va_ids, te_ids = set(tr_df["anon_id"]), set(va_df["anon_id"]), set(te_df["anon_id"])
    te_mask = df["anon_id"].isin(te_ids).to_numpy()
    print(f"\n[Stage 1/4] Lower-Risk SHHS1 Reference Split -> Train: {len(tr_df):,} | Val: {len(va_df):,} | Test: {len(te_df):,}")

    feat_cols = [
        c for c in df.columns
        if c.startswith((
            "tst_", "sleep_efficiency", "waso_", "arousal_index", "resp_index",
            "desat_index", "stage_transition", "pct_", "relpow_", "delta_alpha_",
        ))
    ]
    spec_mean, spec_std = compute_norm_stats(tr_df, seq_dir, norm_scope=args.norm_scope, seed=args.seed, ram_cache=ram_cache)
    train_mean_age = float(tr_df["age"].mean())
    va_ages = va_df["age"].to_numpy(dtype=np.float64)

    per_seed_all_rows: List[dict] = []

    # ------------------------------------------------------------------------
    # STAGE 2: Primary Locked Protocol Across K Independent Seeds + K-Seed Deep Ensemble
    # ------------------------------------------------------------------------
    print(f"\n[Stage 2/4] Training Primary Locked SleepBrainAgeTransformer across K = {len(seeds)} seeds & 40-Feature GBDT...")
    gbdt_primary = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=5, random_state=args.seed)
    gbdt_primary.fit(tr_df[feat_cols].to_numpy(), tr_df["age"].to_numpy())
    df["pred_brain_age_gbdt"] = gbdt_primary.predict(df[feat_cols].to_numpy())
    slope_gbdt, intercept_gbdt = fit_frozen_age_bias(va_ages, df.loc[df["anon_id"].isin(va_ids), "pred_brain_age_gbdt"].to_numpy())

    va_loader_lead = DataLoader(
        WholeNightSleepDataset(va_df, seq_dir, spec_mean, spec_std, crop_mode="leading", ram_cache=ram_cache),
        batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=non_block,
    )
    full_loader_lead = DataLoader(
        WholeNightSleepDataset(df, seq_dir, spec_mean, spec_std, crop_mode="leading", ram_cache=ram_cache),
        batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=non_block,
    )

    pri_seed_preds: List[np.ndarray] = []
    pri_seed_states: Dict[int, Dict[str, torch.Tensor]] = {}
    pri_n_params = 0

    for sd in seeds:
        c_npz = cache_dir / f"primary_locked_trimodal__seed_{sd}__norm_{args.norm_scope}.npz"
        c_pt = cache_dir / f"primary_locked_trimodal__seed_{sd}__norm_{args.norm_scope}.pt"
        if args.resume and c_npz.exists() and c_pt.exists():
            with np.load(c_npz) as cd:
                s_preds = cd["preds"].astype(np.float32)
                pri_n_params = int(cd["n_params"][0])
                ser_info = {k: float(cd[k][0]) for k in cd.files if k.startswith("Test_")}
            pt_obj = torch.load(c_pt, map_location="cpu", weights_only=False)
            pri_seed_states[sd] = pt_obj["model_state"]
            print(f"  [RESUME HIT] Loaded Primary_Locked_Transformer (seed={sd})")
        else:
            set_deterministic_seed(sd)
            gen = torch.Generator()
            gen.manual_seed(sd)
            tr_loader_lead = DataLoader(
                WholeNightSleepDataset(tr_df, seq_dir, spec_mean, spec_std, crop_mode="leading", ram_cache=ram_cache),
                batch_size=args.batch_size, shuffle=True, generator=gen, num_workers=0, pin_memory=non_block,
            )
            set_deterministic_seed(sd)
            p_model = PrimarySleepBrainAgeTransformer(base_age=train_mean_age).to(device)
            pri_n_params = count_trainable_params(p_model)
            p_model, p_state, _ = train_torch_model(
                p_model, f"Primary_Locked_seed{sd}", tr_loader_lead, va_loader_lead, va_ages, device, use_amp, args.epochs, args.lr
            )
            s_preds, ser_info = predict_and_extract_test_ser(p_model, full_loader_lead, te_mask, device)
            pri_seed_states[sd] = p_state
            torch.save({"model_state": p_state, "seed": sd, "variant_config": {"key": "primary_locked_trimodal", "display_name": "Primary SleepBrainAgeTransformer (Leading 1,200-ep)", "protocol": "primary_leading", "use_stage": True, "use_events": True, "use_conv": True, "use_pos_enc": True, "num_layers": 3, "pooling": "salience"}, "base_age": train_mean_age, "spec_mean": torch.as_tensor(spec_mean, dtype=torch.float32), "spec_std": torch.as_tensor(spec_std, dtype=torch.float32)}, c_pt)
            np.savez_compressed(
                c_npz,
                preds=s_preds,
                n_params=np.array([pri_n_params], dtype=np.int64),
                **{k: np.array([v], dtype=np.float64) for k, v in ser_info.items()},
            )

        pri_seed_preds.append(s_preds)
        df[f"pred_brain_age_seed{sd}"] = s_preds
        p_sum, _, _ = evaluate_variant_across_cohorts(
            "primary_locked_trimodal",
            "Primary SleepBrainAgeTransformer (Leading 1,200-ep)",
            pri_n_params,
            df,
            s_preds,
            tr_ids,
            va_ids,
            te_ids,
        )
        p_sum["Seed"] = str(sd)
        p_sum.update(ser_info)
        per_seed_all_rows.append(p_sum)

    # K-Seed Deep Ensemble for Primary Locked SleepBrainAgeTransformer
    pri_ens_preds = np.mean(np.stack(pri_seed_preds, axis=0), axis=0).astype(np.float32)
    va_mask_arr = df["anon_id"].isin(va_ids).to_numpy()
    slope_pri, intercept_pri = fit_frozen_age_bias(va_ages, pri_ens_preds[va_mask_arr])

    torch.save(
        {
            "ensemble_seeds": seeds,
            "seed0_model_state": pri_seed_states[seeds[0]],
            "all_seed_states": pri_seed_states,
            "base_age": train_mean_age,
            "spec_mean": spec_mean,
            "spec_std": spec_std,
            "norm_scope": args.norm_scope,
            "bias_slope": slope_pri,
            "bias_intercept": intercept_pri,
        },
        res_dir / "best_sleep_brain_age_transformer.pt",
    )

    df["pred_brain_age"] = pri_ens_preds
    df["BAG_raw"] = df["pred_brain_age"] - df["age"]
    df["BAG_adj"] = df["BAG_raw"] - (slope_pri * df["age"] + intercept_pri)

    split_col = np.full(len(df), "clinical_or_followup", dtype=object)
    split_col[df["anon_id"].isin(tr_ids)] = "shhs1_healthy_train"
    split_col[df["anon_id"].isin(va_ids)] = "shhs1_healthy_val"
    split_col[df["anon_id"].isin(te_ids)] = "shhs1_healthy_test"
    df["split_role"] = split_col
    df.to_csv(res_dir / "all_cohorts_brain_age_predictions.csv", index=False)

    bench_rows = []
    for eval_name, sub_df in [
        ("SHHS1_Healthy_Internal_Test", df[df["split_role"] == "shhs1_healthy_test"]),
        ("MESA_External_ZeroShot", df[(df["cohort"] == "MESA") & df["age"].notna()]),
    ]:
        if len(sub_df) >= 2:
            y_sub = sub_df["age"].to_numpy()
            m_ens = eval_regression_metrics(y_sub, sub_df["pred_brain_age"].to_numpy())
            seed_maes = [eval_regression_metrics(y_sub, sub_df[f"pred_brain_age_seed{sd}"].to_numpy())["MAE"] for sd in seeds]
            m_gb = eval_regression_metrics(y_sub, sub_df["pred_brain_age_gbdt"].to_numpy())
            bench_rows.append({
                "Cohort_Eval": eval_name,
                "Model": f"WholeNight_Transformer_{len(seeds)}Seed_Ensemble",
                "Num_Seeds": len(seeds),
                "SingleSeed_MAE_Mean": float(np.mean(seed_maes)),
                "SingleSeed_MAE_SD": float(np.std(seed_maes, ddof=1)) if len(seed_maes) > 1 else 0.0,
                **m_ens,
            })
            bench_rows.append({
                "Cohort_Eval": eval_name,
                "Model": "Spectral_GBDT_Baseline",
                "Num_Seeds": 1,
                "SingleSeed_MAE_Mean": m_gb["MAE"],
                "SingleSeed_MAE_SD": 0.0,
                **m_gb,
            })
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(res_dir / "model_comparison_metrics.csv", index=False)
    if not bench_df.empty:
        print("\n  [Primary K-Seed Ensemble vs Single-Seed Mean ± SD vs GBDT]")
        print(bench_df.to_string(index=False))

    export_primary_clinical_and_sensitivity_tables(
        df, gbdt_primary, feat_cols, tr_ids, va_ids, te_ids, slope_gbdt, intercept_gbdt, res_dir
    )

    # ------------------------------------------------------------------------
    # STAGE 3: Controlled Modality & Architectural Ablation Suite (V0..V7 Across K Seeds + Ensemble)
    # ------------------------------------------------------------------------
    variants_to_run = FULL_ABLATION_VARIANTS if args.ablation_mode == "full" else CORE_ABLATION_VARIANTS
    print(f"\n[Stage 3/4] Running Controlled Ablation Suite across K = {len(seeds)} seeds (V0 + {[v.key for v in variants_to_run]})...")

    ens_summaries: List[dict] = []
    abs_errors_by_key: Dict[str, np.ndarray] = {}
    bag_adj_by_key: Dict[str, np.ndarray] = {}
    ens_preds_by_key: Dict[str, np.ndarray] = {"primary_locked_trimodal": pri_ens_preds}

    pri_ens_sum, _, _ = evaluate_variant_across_cohorts(
        "primary_locked_trimodal",
        "Primary SleepBrainAgeTransformer (Leading 1,200-ep)",
        pri_n_params,
        df,
        pri_ens_preds,
        tr_ids,
        va_ids,
        te_ids,
    )

    # V0 Tabular GBDT across K seeds
    v0_seed_preds = []
    for sd in seeds:
        gbdt_v0 = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=5, random_state=sd)
        gbdt_v0.fit(tr_df[feat_cols].to_numpy(), tr_df["age"].to_numpy())
        p_v0 = gbdt_v0.predict(df[feat_cols].to_numpy()).astype(np.float32)
        v0_seed_preds.append(p_v0)
        v0_s, _, _ = evaluate_variant_across_cohorts(
            "0_tabular_gbdt_40feat", "V0. 40-Feature Tabular GBDT Baseline", 0, df, p_v0, tr_ids, va_ids, te_ids
        )
        v0_s["Seed"] = str(sd)
        per_seed_all_rows.append(v0_s)

    v0_ens_preds = np.mean(np.stack(v0_seed_preds, axis=0), axis=0).astype(np.float32)
    pred_table = df.loc[te_mask, ["anon_id", "anon_subject", "age", "sex", "bmi", "ahi"]].copy()
    pred_table["pred_0_tabular_gbdt_40feat"] = v0_ens_preds[te_mask]
    v0_sum, v0_err, v0_bag = evaluate_variant_across_cohorts(
        "0_tabular_gbdt_40feat", "V0. 40-Feature Tabular GBDT Baseline", 0, df, v0_ens_preds, tr_ids, va_ids, te_ids
    )
    ens_summaries.append(v0_sum)
    abs_errors_by_key["0_tabular_gbdt_40feat"] = v0_err
    bag_adj_by_key["0_tabular_gbdt_40feat"] = v0_bag
    ens_preds_by_key["0_tabular_gbdt_40feat"] = v0_ens_preds

    va_loader_mid = DataLoader(
        WholeNightSleepDataset(va_df, seq_dir, spec_mean, spec_std, crop_mode="midpoint", ram_cache=ram_cache),
        batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=non_block,
    )
    full_loader_mid = DataLoader(
        WholeNightSleepDataset(df, seq_dir, spec_mean, spec_std, crop_mode="midpoint", ram_cache=ram_cache),
        batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=non_block,
    )

    all_cohorts_export = df[["anon_id", "anon_subject", "cohort", "visit", "age", "sex", "race", "bmi", "ahi"]].copy()
    wear_models_list: List[Tuple[int, ConfigurableSleepBrainAgeTransformer]] = []
    full_models_list: List[Tuple[int, ConfigurableSleepBrainAgeTransformer]] = []

    for variant in variants_to_run:
        v_seed_preds: List[np.ndarray] = []
        v_params = 0
        v_seed0_state: Optional[Dict[str, torch.Tensor]] = None

        for sd in seeds:
            c_npz = cache_dir / f"{variant.key}__seed_{sd}__norm_{args.norm_scope}.npz"
            c_pt = cache_dir / f"{variant.key}__seed_{sd}__norm_{args.norm_scope}.pt"
            need_pt = True

            if args.resume and c_npz.exists() and ((not need_pt) or c_pt.exists()):
                with np.load(c_npz) as cd:
                    vp = cd["preds"].astype(np.float32)
                    v_params = int(cd["n_params"][0])
                    ser_info = {k: float(cd[k][0]) for k in cd.files if k.startswith("Test_")}
                v_model = ConfigurableSleepBrainAgeTransformer(variant=variant, base_age=train_mean_age).to(device)
                if need_pt:
                    pt_obj = torch.load(c_pt, map_location="cpu", weights_only=False)
                    v_model.load_state_dict(pt_obj["model_state"])
                    v_model.eval()
                    if sd == seeds[0]:
                        v_seed0_state = pt_obj["model_state"]
                print(f"  [RESUME HIT] Loaded ({variant.key}, seed={sd})")
            else:
                set_deterministic_seed(sd)
                gen = torch.Generator()
                gen.manual_seed(sd)
                tr_loader_mid = DataLoader(
                    WholeNightSleepDataset(tr_df, seq_dir, spec_mean, spec_std, crop_mode="midpoint", ram_cache=ram_cache),
                    batch_size=args.batch_size, shuffle=True, generator=gen, num_workers=0, pin_memory=non_block,
                )
                set_deterministic_seed(sd)
                v_model = ConfigurableSleepBrainAgeTransformer(variant=variant, base_age=train_mean_age).to(device)
                v_params = count_trainable_params(v_model)
                v_model, v_state, _ = train_torch_model(
                    v_model, f"{variant.key}_seed{sd}", tr_loader_mid, va_loader_mid, va_ages, device, use_amp, args.epochs, args.lr
                )
                vp, ser_info = predict_and_extract_test_ser(v_model, full_loader_mid, te_mask, device)
                if sd == seeds[0]:
                    v_seed0_state = v_state
                if need_pt:
                    torch.save({"model_state": v_state, "seed": sd, "variant_config": variant.__dict__, "base_age": train_mean_age, "spec_mean": torch.as_tensor(spec_mean, dtype=torch.float32), "spec_std": torch.as_tensor(spec_std, dtype=torch.float32)}, c_pt)
                np.savez_compressed(
                    c_npz,
                    preds=vp,
                    n_params=np.array([v_params], dtype=np.int64),
                    **{k: np.array([v], dtype=np.float64) for k, v in ser_info.items()},
                )

            v_seed_preds.append(vp)
            vs_row, _, _ = evaluate_variant_across_cohorts(
                variant.key, variant.display_name, v_params, df, vp, tr_ids, va_ids, te_ids
            )
            vs_row["Seed"] = str(sd)
            vs_row.update(ser_info)
            per_seed_all_rows.append(vs_row)

            if variant.key == "1_pure_c4m1_wearable":
                wear_models_list.append((sd, v_model))
            elif variant.key == "7_full_trimodal_salience":
                full_models_list.append((sd, v_model))

        v_ens_preds = np.mean(np.stack(v_seed_preds, axis=0), axis=0).astype(np.float32)
        v_sum, v_err, v_bag = evaluate_variant_across_cohorts(
            variant.key, variant.display_name, v_params, df, v_ens_preds, tr_ids, va_ids, te_ids
        )
        ens_summaries.append(v_sum)
        abs_errors_by_key[variant.key] = v_err
        bag_adj_by_key[variant.key] = v_bag
        ens_preds_by_key[variant.key] = v_ens_preds
        pred_table[f"pred_{variant.key}"] = v_ens_preds[te_mask]

        if variant.key == "1_pure_c4m1_wearable":
            all_cohorts_export["pred_pure_c4m1_wearable"] = v_ens_preds
            all_cohorts_export["BAG_adj_pure_c4m1_wearable"] = v_bag
            torch.save(
                {
                    "variant_key": variant.key,
                    "variant_config": variant.__dict__,
                    "ensemble_seeds": seeds,
                    "model_state": v_seed0_state,
                    "base_age": train_mean_age,
                    "spec_mean": spec_mean,
                    "spec_std": spec_std,
                    "bias_slope": v_sum["Val_Bias_Slope_alpha"],
                    "bias_intercept": v_sum["Val_Bias_Intercept_beta"],
                },
                res_dir / "pure_c4m1_wearable_transformer.pt",
            )
        elif variant.key == "7_full_trimodal_salience":
            all_cohorts_export["pred_full_trimodal"] = v_ens_preds
            all_cohorts_export["BAG_adj_full_trimodal"] = v_bag
            torch.save(
                {
                    "variant_key": variant.key,
                    "variant_config": variant.__dict__,
                    "ensemble_seeds": seeds,
                    "model_state": v_seed0_state,
                    "base_age": train_mean_age,
                    "spec_mean": spec_mean,
                    "spec_std": spec_std,
                    "bias_slope": v_sum["Val_Bias_Slope_alpha"],
                    "bias_intercept": v_sum["Val_Bias_Intercept_beta"],
                },
                res_dir / "full_trimodal_salience_ablation.pt",
            )

    per_seed_df = pd.DataFrame(per_seed_all_rows)
    per_seed_df.to_csv(res_dir / "multiseed_per_seed_metrics.csv", index=False)

    full_ens_df = pd.DataFrame([pri_ens_sum] + ens_summaries)
    full_ens_df.to_csv(res_dir / "multiseed_ensemble_metrics.csv", index=False)
    ms_sum_df = export_multiseed_comparison_tables(per_seed_df, full_ens_df, ens_preds_by_key, df, te_mask, seeds, res_dir)
    ms_lookup = ms_sum_df.set_index("Variant_Key").to_dict("index")

    # Pairwise paired contrasts vs V7 on K-seed ensemble + attach Single-Seed Mean ± SD columns
    ref_key = "7_full_trimodal_salience"
    ref_err = abs_errors_by_key.get(ref_key)
    for row in ens_summaries:
        k = row["Variant_Key"]
        ms_r = ms_lookup.get(k, {})
        row["Num_Seeds_Ensembled"] = len(seeds)
        row["SingleSeed_SHHS1_MAE_Mean"] = ms_r.get("SHHS1_Test_MAE_Mean", np.nan)
        row["SingleSeed_SHHS1_MAE_SD"] = ms_r.get("SHHS1_Test_MAE_SD", np.nan)
        row["SingleSeed_MESA_MAE_Mean"] = ms_r.get("MESA_ZeroShot_MAE_Mean", np.nan)
        row["SingleSeed_MESA_MAE_SD"] = ms_r.get("MESA_ZeroShot_MAE_SD", np.nan)
        row["SingleSeed_5yr_Stability_r_Mean"] = ms_r.get("SHHS_Unseen_5yr_Stability_r_Mean", np.nan)
        row["SingleSeed_5yr_Stability_r_SD"] = ms_r.get("SHHS_Unseen_5yr_Stability_r_SD", np.nan)
        row["SingleSeed_Cox_HR_Mean"] = ms_r.get("SHHS_Mortality_HR_per5yr_Mean", np.nan)
        row["SingleSeed_Cox_HR_SD"] = ms_r.get("SHHS_Mortality_HR_per5yr_SD", np.nan)
        row["Cox_p_lt_0.05_Seed_Pct"] = ms_r.get("Cox_p_lt_0.05_Rate_Pct", np.nan)

        err_k = abs_errors_by_key.get(k)
        if ref_err is None or err_k is None or len(ref_err) != len(err_k) or len(ref_err) < 2 or k == ref_key:
            row["Delta_MAE_vs_Full"] = 0.0 if k == ref_key else np.nan
            row["Delta_MAE_CI95_lo"] = np.nan
            row["Delta_MAE_CI95_hi"] = np.nan
            row["Paired_t_p_vs_Full"] = np.nan
            row["Wilcoxon_p_vs_Full"] = np.nan
            continue
        diff = err_k - ref_err
        m_diff = float(np.mean(diff))
        sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        ci_h = float(stats.t.ppf(0.975, df=len(diff) - 1) * sd_diff / np.sqrt(len(diff))) if len(diff) > 1 else np.nan
        row["Delta_MAE_vs_Full"] = m_diff
        row["Delta_MAE_CI95_lo"] = m_diff - ci_h
        row["Delta_MAE_CI95_hi"] = m_diff + ci_h
        if np.allclose(diff, 0.0):
            row["Paired_t_p_vs_Full"] = 1.0
            row["Wilcoxon_p_vs_Full"] = 1.0
        else:
            row["Paired_t_p_vs_Full"] = float(stats.ttest_rel(err_k, ref_err).pvalue)
            try:
                row["Wilcoxon_p_vs_Full"] = float(stats.wilcoxon(diff, zero_method="wilcox").pvalue)
            except ValueError:
                row["Wilcoxon_p_vs_Full"] = np.nan

    metrics_df = pd.DataFrame(ens_summaries)
    metrics_df.to_csv(res_dir / "ablation_study_metrics.csv", index=False)
    metrics_df.to_csv(res_dir / "c4m1_experiment_metrics.csv", index=False)
    pred_table.to_csv(res_dir / "ablation_test_predictions.csv", index=False)
    all_cohorts_export.to_csv(res_dir / "wearable_vs_full_all_cohorts_predictions.csv", index=False)

    # Bland-Altman & Paired Bootstrap Longitudinal Delta-r Audit (V1 vs V7 Ensemble)
    if "1_pure_c4m1_wearable" in ens_preds_by_key and "7_full_trimodal_salience" in ens_preds_by_key:
        p_v1 = ens_preds_by_key["1_pure_c4m1_wearable"][te_mask].astype(np.float64)
        p_v7 = ens_preds_by_key["7_full_trimodal_salience"][te_mask].astype(np.float64)
        diff_17 = p_v1 - p_v7
        bias_17 = float(np.mean(diff_17))
        sd_17 = float(np.std(diff_17, ddof=1)) if len(diff_17) > 1 else 0.0
        loa_lo, loa_hi = bias_17 - 1.96 * sd_17, bias_17 + 1.96 * sd_17

        w_b = df[["anon_id", "anon_subject", "cohort", "visit"]].copy()
        w_b["b1"] = bag_adj_by_key["1_pure_c4m1_wearable"]
        w_b["b7"] = bag_adj_by_key["7_full_trimodal_salience"]
        u1 = w_b[(w_b["cohort"] == "SHHS") & (w_b["visit"] == "shhs1") & (~w_b["anon_id"].isin(tr_ids | va_ids))].set_index("anon_subject")
        u2 = w_b[(w_b["cohort"] == "SHHS") & (w_b["visit"] == "shhs2")].set_index("anon_subject")
        pu = u1.join(u2, lsuffix="_1", rsuffix="_2", how="inner").dropna(subset=["b1_1", "b1_2", "b7_1", "b7_2"])
        boot_dr, boot_lo, boot_hi = np.nan, np.nan, np.nan
        if len(pu) >= 10:
            rng_b = np.random.default_rng(args.seed)
            b1_x, b1_y = pu["b1_1"].to_numpy(), pu["b1_2"].to_numpy()
            b7_x, b7_y = pu["b7_1"].to_numpy(), pu["b7_2"].to_numpy()
            drs = []
            for _ in range(2000):
                ii = rng_b.integers(0, len(pu), size=len(pu))
                if np.std(b1_x[ii]) > 1e-6 and np.std(b1_y[ii]) > 1e-6 and np.std(b7_x[ii]) > 1e-6 and np.std(b7_y[ii]) > 1e-6:
                    r7 = np.corrcoef(b7_x[ii], b7_y[ii])[0, 1]
                    r1 = np.corrcoef(b1_x[ii], b1_y[ii])[0, 1]
                    drs.append(r7 - r1)
            if drs:
                boot_dr = float(np.mean(drs))
                boot_lo, boot_hi = float(np.percentile(drs, 2.5)), float(np.percentile(drs, 97.5))

        pd.DataFrame([{
            "num_seeds_ensembled": len(seeds),
            "test_n": int(len(p_v1)),
            "pearson_r_V1_vs_V7": float(np.corrcoef(p_v1, p_v7)[0, 1]) if len(p_v1) > 2 else np.nan,
            "mean_abs_diff_V1_V7_yr": float(np.mean(np.abs(diff_17))),
            "bland_altman_bias_V1_minus_V7_yr": bias_17,
            "bland_altman_sd_yr": sd_17,
            "bland_altman_95_LoA_lo_yr": loa_lo,
            "bland_altman_95_LoA_hi_yr": loa_hi,
            "count_abs_diff_gt_5yr": int(np.sum(np.abs(diff_17) > 5.0)),
            "unseen_longitudinal_pairs_n": int(len(pu)),
            "bootstrap_delta_r_V7_minus_V1": boot_dr,
            "bootstrap_delta_r_ci95_lo": boot_lo,
            "bootstrap_delta_r_ci95_hi": boot_hi,
        }]).to_csv(res_dir / "v1_vs_v7_bland_altman_audit.csv", index=False)

    # ------------------------------------------------------------------------
    # STAGE 4: Multi-Seed & Ensemble Salience Gate Enrichment Ratio (SER) Profiling (V1 vs V7)
    # ------------------------------------------------------------------------
    assert len(wear_models_list) > 0 and len(full_models_list) > 0
    print(f"\n[Stage 4/4] Extracting Multi-Seed & {len(seeds)}-Seed Ensemble Salience Gate SER across cohorts...")
    unseen_severe_osa = df[
        (df["cohort"] == "SHHS")
        & (df["visit"] == "shhs1")
        & (~df["anon_id"].isin(tr_ids | va_ids))
        & (df["ahi"].fillna(0.0) >= 30.0)
    ].copy()
    mesa_df = df[(df["cohort"] == "MESA") & df["age"].notna()].copy()

    sub_te, seed_te, b20_te_full, b20_te_wear, b20_te_full_seeds, b20_te_wear_seeds, exemplar = profile_salience_pooling_multiseed(
        te_df, "SHHS1_Healthy_Test", seq_dir, full_models_list, wear_models_list, spec_mean, spec_std, device, args.batch_size, ram_cache
    )
    frames = [sub_te]
    seed_frames = [seed_te]

    te_no_def_mask = (sub_te["is_default_n2_only"] == 0).to_numpy()
    if int(te_no_def_mask.sum()) >= 5 and int(te_no_def_mask.sum()) < len(sub_te):
        sub_te_nodef = sub_te[te_no_def_mask].copy()
        sub_te_nodef["cohort_group"] = "SHHS1_Healthy_Test_ExclDefaultN2"
        frames.append(sub_te_nodef)

    b20_osa_full = np.empty((0, 20), dtype=np.float64)
    if len(unseen_severe_osa) >= 3:
        sub_osa, seed_osa, b20_osa_full, _, _, _, _ = profile_salience_pooling_multiseed(
            unseen_severe_osa, "SHHS1_Unseen_Severe_OSA", seq_dir, full_models_list, wear_models_list, spec_mean, spec_std, device, args.batch_size, ram_cache
        )
        frames.append(sub_osa)
        seed_frames.append(seed_osa)
    if len(mesa_df) >= 3:
        sub_mesa, seed_mesa, _, _, _, _, _ = profile_salience_pooling_multiseed(
            mesa_df, "MESA_ZeroShot", seq_dir, full_models_list, wear_models_list, spec_mean, spec_std, device, args.batch_size, ram_cache
        )
        frames.append(sub_mesa)
        seed_frames.append(seed_mesa)

    subj_all = pd.concat(frames, ignore_index=True)
    seed_sal_all = pd.concat(seed_frames, ignore_index=True)
    stage_df, cycle_df = summarize_stage_and_cycle_tables(subj_all)

    # Compute cross-seed stability summary for Salience SER
    stab_rows = []
    for (coh, mlbl), grp in seed_sal_all.groupby(["Cohort", "Model"], sort=False):
        r_st: dict = {"Cohort": coh, "Model": mlbl, "Num_Seeds": len(grp)}
        for col in [c for c in grp.columns if c.startswith(("SER_", "Share_", "Epoch_"))]:
            v = grp[col].dropna().to_numpy(dtype=np.float64)
            r_st[f"{col}_AcrossSeeds_Mean"] = float(np.mean(v)) if len(v) else np.nan
            r_st[f"{col}_AcrossSeeds_SD"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        stab_rows.append(r_st)
    seed_stab_df = pd.DataFrame(stab_rows)

    subj_all.to_csv(res_dir / "salience_subject_summary.csv", index=False)
    seed_sal_all.to_csv(res_dir / "salience_multiseed_per_seed_stage_cycle.csv", index=False)
    seed_stab_df.to_csv(res_dir / "salience_multiseed_seed_stability_summary.csv", index=False)
    stage_df.to_csv(res_dir / "salience_by_sleep_stage.csv", index=False)
    cycle_df.to_csv(res_dir / "salience_by_night_cycle.csv", index=False)

    np.savez_compressed(
        res_dir / "salience_twenty_bins.npz",
        ages_te=sub_te["age"].to_numpy(dtype=np.float32),
        bins20_test_full=b20_te_full.astype(np.float32),
        bins20_test_wear=b20_te_wear.astype(np.float32),
        bins20_osa_full=b20_osa_full.astype(np.float32),
        bins20_test_full_seeds=b20_te_full_seeds.astype(np.float32),
        bins20_test_wear_seeds=b20_te_wear_seeds.astype(np.float32),
    )
    if exemplar is not None:
        np.savez_compressed(res_dir / "salience_exemplar_night.npz", **exemplar)

    mins = (time.time() - t_start) / 60.0
    print(f"\n[DONE] Completed K = {len(seeds)} seeds + Deep Ensemble computation in {mins:.1f} min!")
    print(f"  - Local results directory : {res_dir}")
    print("  - Next step (plot figures): python step3_local_plot_figures.py")


if __name__ == "__main__":
    main()
