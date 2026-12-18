"""
High-level `SleepBrainAgePredictor` inference engine for external researchers.
Supports single-seed checkpoints, multi-seed ensemble bundles (`members`), or a list/directory
of multiple seed checkpoints, plus diagnostic night report visualization.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .checkpoints import load_sanitized_checkpoint
from .models import MAX_EPOCHS_NIGHT, ModelVariant, build_model_from_spec
from .signal_io import (
    SPEC_FREQS,
    condition_eeg_waveform_to_100hz,
    extract_welch_log_psd_and_tabular,
    load_annotations_flexible,
    load_custom_edf_c4m1,
    trim_active_sleep_window,
)


def select_best_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class NightPredictionResult:
    recording_id: str
    model_key: str
    model_display_name: str
    derivation_used: str
    native_sfreq_hz: float
    num_ensemble_members: int
    seeds_used: List[int]
    n_valid_epochs_used: int
    active_duration_hours: float
    has_stage_annotations: bool
    has_event_annotations: bool
    predicted_brain_age_yr: float
    ensemble_seed_std_yr: float
    per_seed_predictions_yr: List[float]
    chronological_age_yr: Optional[float]
    bag_raw_yr: Optional[float]
    bag_adj_yr: Optional[float]
    val_bias_alpha: float
    val_bias_beta: float
    salience_ser: np.ndarray        # shape (L_valid,) where uniform pooling = 1.00x
    salience_weights: np.ndarray    # shape (L_valid,) summing to 1.0
    log_psd_window: np.ndarray      # shape (L_valid, 64)
    stages_window: np.ndarray       # shape (L_valid,) in {-1, 0, 1, 2, 3, 4}
    summary_biomarkers: Dict[str, float]

    def to_summary_dict(self) -> Dict[str, object]:
        stage_ser = {}
        for sc, sname in [(0, "Wake"), (1, "N1"), (2, "N2"), (3, "N3"), (4, "REM")]:
            idx = np.where(self.stages_window == sc)[0]
            stage_ser[f"mean_SER_{sname}"] = float(np.mean(self.salience_ser[idx])) if len(idx) > 0 else float("nan")
        q_edges = np.linspace(0, len(self.salience_ser), 5, dtype=int)
        q_ser = {
            f"mean_SER_Q{q}": float(np.mean(self.salience_ser[q_edges[q - 1] : q_edges[q]]))
            if q_edges[q] > q_edges[q - 1]
            else float("nan")
            for q in range(1, 5)
        }
        return {
            "recording_id": self.recording_id,
            "model_key": self.model_key,
            "num_ensemble_seeds": self.num_ensemble_members,
            "derivation_used": self.derivation_used,
            "native_sfreq_hz": round(self.native_sfreq_hz, 2),
            "valid_epochs_30s": self.n_valid_epochs_used,
            "active_hours": round(self.active_duration_hours, 2),
            "has_stages": self.has_stage_annotations,
            "has_events": self.has_event_annotations,
            "chronological_age_yr": self.chronological_age_yr if self.chronological_age_yr is not None else float("nan"),
            "predicted_brain_age_yr": round(self.predicted_brain_age_yr, 4),
            "ensemble_seed_std_yr": round(self.ensemble_seed_std_yr, 4),
            "BAG_raw_yr": round(self.bag_raw_yr, 4) if self.bag_raw_yr is not None else float("nan"),
            "BAG_adj_yr": round(self.bag_adj_yr, 4) if self.bag_adj_yr is not None else float("nan"),
            **stage_ser,
            **q_ser,
        }


class SleepBrainAgePredictor:
    """Turnkey inference wrapper around sanitized single-seed or K-seed ensemble checkpoints."""

    def __init__(
        self,
        models: List[Tuple[int, torch.nn.Module]],
        variant: ModelVariant,
        spec_mean: np.ndarray,
        spec_std: np.ndarray,
        val_bias_alpha: float,
        val_bias_beta: float,
        device: torch.device,
    ):
        self.models = models
        self.variant = variant
        self.spec_mean = np.asarray(spec_mean, dtype=np.float32).reshape(64)
        self.spec_std = np.maximum(np.asarray(spec_std, dtype=np.float32).reshape(64), 1e-4)
        self.val_bias_alpha = float(val_bias_alpha)
        self.val_bias_beta = float(val_bias_beta)
        self.device = device

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path, Sequence[Union[str, Path]]],
        device: str = "auto",
    ) -> "SleepBrainAgePredictor":
        """Load one sanitized `.pt` checkpoint (single-seed or multi-seed ensemble bundle)
        or a list of `.pt` seed checkpoints sharing the same model variant."""
        dev = select_best_device(device)
        paths = (
            [Path(p) for p in checkpoint_path]
            if isinstance(checkpoint_path, (list, tuple))
            else [Path(checkpoint_path)]
        )
        first = load_sanitized_checkpoint(paths[0], map_location="cpu")
        base_age = float(first["base_age"])
        vspec = first["variant_spec"]
        spec_mean = first["spec_mean"].numpy()
        spec_std = first["spec_std"].numpy()

        loaded_models: List[Tuple[int, torch.nn.Module]] = []
        variant_obj: Optional[ModelVariant] = None

        for p in paths:
            ckpt = load_sanitized_checkpoint(p, map_location="cpu")
            if ckpt["variant_spec"]["key"] != vspec["key"]:
                raise ValueError("Cannot ensemble checkpoints from different model variants")
            members = ckpt.get("members") or [{"seed": ckpt.get("seed", 42), "model_state": ckpt["model_state"]}]
            for mem in members:
                model, variant_obj = build_model_from_spec(vspec, base_age=base_age)
                model.load_state_dict(mem["model_state"], strict=True)
                model.to(dev)
                model.eval()
                loaded_models.append((int(mem["seed"]), model))

        assert variant_obj is not None and len(loaded_models) > 0
        # Use 5-seed ensemble calibration slope when multiple seeds are loaded, otherwise checkpoint's val_bias
        if len(loaded_models) > 1 and "ens5_ref_bias_alpha" in first:
            alpha = float(first["ens5_ref_bias_alpha"])
            beta = float(first["ens5_ref_bias_beta"])
        else:
            alpha = float(first["val_bias_alpha"])
            beta = float(first["val_bias_beta"])

        return cls(
            models=loaded_models,
            variant=variant_obj,
            spec_mean=spec_mean,
            spec_std=spec_std,
            val_bias_alpha=alpha,
            val_bias_beta=beta,
            device=dev,
        )

    @torch.no_grad()
    def predict_spectrogram(
        self,
        log_psd_64: np.ndarray,
        chronological_age: Optional[float] = None,
        stages: Optional[np.ndarray] = None,
        events: Optional[np.ndarray] = None,
        recording_id: str = "recording",
        derivation_used: str = "C4-M1",
        native_sfreq_hz: float = 100.0,
        summary_biomarkers: Optional[Dict[str, float]] = None,
    ) -> NightPredictionResult:
        """Run inference directly on a pre-extracted `(n_epochs, 64)` log10 Welch PSD array."""
        lp = np.asarray(log_psd_64, dtype=np.float32)
        if lp.ndim != 2 or lp.shape[1] != 64:
            raise ValueError(f"Expected log_psd_64 shape (n_epochs, 64), got {lp.shape}")
        n_total = lp.shape[0]
        if n_total < 20:
            raise ValueError(f"Recording has only {n_total} 30-s epochs (< 10 min); >= 20 epochs required.")

        has_stages = stages is not None and bool(np.any(np.asarray(stages) >= 0))
        has_events = events is not None and bool(np.any(np.asarray(events) > 0))
        if self.variant.use_stage and not has_stages:
            raise ValueError(
                f"Model '{self.variant.key}' requires sleep stage annotations, but none were provided. "
                f"Use 'v1_pure_c4m1_wearable.pt' (--model v1) for un-staged raw EEG recordings!"
            )

        st_raw = np.full(n_total, -1, dtype=np.int64) if stages is None else np.asarray(stages, dtype=np.int64)
        ev_raw = np.zeros((n_total, 3), dtype=np.float32) if events is None else np.asarray(events, dtype=np.float32)
        ev_log = np.log1p(np.maximum(ev_raw, 0.0))

        crop_midpoint = self.variant.protocol != "primary_leading"
        if n_total > MAX_EPOCHS_NIGHT:
            start = ((n_total - MAX_EPOCHS_NIGHT) // 2) if crop_midpoint else 0
            lp_win = lp[start : start + MAX_EPOCHS_NIGHT]
            st_win = st_raw[start : start + MAX_EPOCHS_NIGHT]
            ev_win = ev_log[start : start + MAX_EPOCHS_NIGHT]
            valid_len = MAX_EPOCHS_NIGHT
        else:
            lp_win = lp
            st_win = st_raw
            ev_win = ev_log
            valid_len = n_total

        x_spec = np.zeros((1, MAX_EPOCHS_NIGHT, 64), dtype=np.float32)
        x_stage = np.full((1, MAX_EPOCHS_NIGHT), 5, dtype=np.int64)
        x_ev = np.zeros((1, MAX_EPOCHS_NIGHT, 3), dtype=np.float32)
        pad_mask = np.ones((1, MAX_EPOCHS_NIGHT), dtype=bool)

        x_spec[0, :valid_len] = (lp_win - self.spec_mean) / self.spec_std
        x_stage[0, :valid_len] = np.where(st_win < 0, 5, st_win)
        x_ev[0, :valid_len] = ev_win
        pad_mask[0, :valid_len] = False

        t_spec = torch.from_numpy(x_spec).to(self.device)
        t_stage = torch.from_numpy(x_stage).to(self.device)
        t_ev = torch.from_numpy(x_ev).to(self.device)
        t_mask = torch.from_numpy(pad_mask).to(self.device)

        seed_preds: List[float] = []
        seed_weights: List[np.ndarray] = []
        seeds_used: List[int] = []
        for sd, mdl in self.models:
            pred_t, w_t = mdl.forward_with_weights(t_spec, t_stage, t_ev, t_mask)
            seed_preds.append(float(pred_t.squeeze().cpu().item()))
            seed_weights.append(w_t.squeeze(0).cpu().numpy()[:valid_len].astype(np.float64))
            seeds_used.append(sd)

        pred_mean = float(np.mean(seed_preds))
        pred_std = float(np.std(seed_preds, ddof=1)) if len(seed_preds) > 1 else 0.0
        w_ens = np.mean(np.stack(seed_weights, axis=0), axis=0)
        w_ens = w_ens / max(1e-12, float(w_ens.sum()))
        ser_ens = (w_ens * float(valid_len)).astype(np.float32)

        bag_raw = None
        bag_adj = None
        if chronological_age is not None and not np.isnan(float(chronological_age)):
            y = float(chronological_age)
            bag_raw = pred_mean - y
            bag_adj = bag_raw - (self.val_bias_alpha * y + self.val_bias_beta)

        return NightPredictionResult(
            recording_id=recording_id,
            model_key=self.variant.key,
            model_display_name=self.variant.display_name,
            derivation_used=derivation_used,
            native_sfreq_hz=native_sfreq_hz,
            num_ensemble_members=len(self.models),
            seeds_used=seeds_used,
            n_valid_epochs_used=int(valid_len),
            active_duration_hours=float(valid_len * 30.0 / 3600.0),
            has_stage_annotations=has_stages,
            has_event_annotations=has_events,
            predicted_brain_age_yr=pred_mean,
            ensemble_seed_std_yr=pred_std,
            per_seed_predictions_yr=seed_preds,
            chronological_age_yr=float(chronological_age) if chronological_age is not None else None,
            bag_raw_yr=bag_raw,
            bag_adj_yr=bag_adj,
            val_bias_alpha=self.val_bias_alpha,
            val_bias_beta=self.val_bias_beta,
            salience_ser=ser_ens,
            salience_weights=w_ens.astype(np.float32),
            log_psd_window=lp_win,
            stages_window=st_win.astype(np.int8),
            summary_biomarkers=summary_biomarkers or {},
        )

    def predict_waveform(
        self,
        eeg_uv: np.ndarray,
        sfreq: float,
        chronological_age: Optional[float] = None,
        stages: Optional[np.ndarray] = None,
        events: Optional[np.ndarray] = None,
        recording_id: str = "custom_waveform",
        derivation_used: str = "C4-M1",
        auto_spectral_trim_when_unstaged: bool = False,
    ) -> NightPredictionResult:
        """Run end-to-end signal conditioning (0.3-35 Hz filter, 100 Hz resampling, Welch PSD)
        and brain-age inference on a 1D EEG waveform in microvolts (uV)."""
        cond_100 = condition_eeg_waveform_to_100hz(eeg_uv, sfreq=sfreq, target_sfreq=100)
        epoch_len = 3000  # 30 seconds at 100 Hz
        n_epochs = len(cond_100) // epoch_len
        if n_epochs < 40:
            raise ValueError(f"Recording too short ({n_epochs * 0.5:.1f} min); at least 20 minutes (40 epochs) required.")
        epochs_uv = cond_100[: n_epochs * epoch_len].reshape(n_epochs, epoch_len)
        ep_trim, st_trim, ev_trim, _, _ = trim_active_sleep_window(
            epochs_uv,
            stages=stages,
            events=events,
            auto_spectral_trim_when_unstaged=auto_spectral_trim_when_unstaged,
        )
        log_psd_64, bio = extract_welch_log_psd_and_tabular(ep_trim, stages=st_trim, events=ev_trim, sfreq=100)
        return self.predict_spectrogram(
            log_psd_64=log_psd_64,
            chronological_age=chronological_age,
            stages=st_trim,
            events=ev_trim,
            recording_id=recording_id,
            derivation_used=derivation_used,
            native_sfreq_hz=float(sfreq),
            summary_biomarkers=bio,
        )

    def predict_edf(
        self,
        edf_path: Union[str, Path],
        chronological_age: Optional[float] = None,
        channel: Optional[str] = None,
        channel_pos: Optional[str] = None,
        channel_ref: Optional[str] = None,
        annotations_path: Optional[Union[str, Path]] = None,
        auto_spectral_trim_when_unstaged: bool = False,
    ) -> NightPredictionResult:
        """Load any clinical or wearable `.edf` file, optionally pair `.xml`/`.csv`/`.tsv`/`.txt`
        sleep stages & events, and return predicted brain age, BAG_adj, and Salience SER(t)."""
        p = Path(edf_path)
        cond_100, resolved_ch, native_fs = load_custom_edf_c4m1(
            p, channel=channel, channel_pos=channel_pos, channel_ref=channel_ref, target_sfreq=100
        )
        n_epochs = len(cond_100) // 3000
        if n_epochs < 40:
            raise ValueError(f"{p.name}: Recording too short ({n_epochs * 0.5:.1f} min < 20 min minimum)")
        epochs_uv = cond_100[: n_epochs * 3000].reshape(n_epochs, 3000)

        stages, events = None, None
        if annotations_path is not None:
            stages, events = load_annotations_flexible(Path(annotations_path), n_epochs=n_epochs, epoch_sec=30)

        ep_trim, st_trim, ev_trim, _, _ = trim_active_sleep_window(
            epochs_uv,
            stages=stages,
            events=events,
            auto_spectral_trim_when_unstaged=auto_spectral_trim_when_unstaged,
        )
        log_psd_64, bio = extract_welch_log_psd_and_tabular(ep_trim, stages=st_trim, events=ev_trim, sfreq=100)
        return self.predict_spectrogram(
            log_psd_64=log_psd_64,
            chronological_age=chronological_age,
            stages=st_trim,
            events=ev_trim,
            recording_id=p.stem,
            derivation_used=resolved_ch,
            native_sfreq_hz=native_fs,
            summary_biomarkers=bio,
        )

    @staticmethod
    def plot_night_report(result: NightPredictionResult, save_path: Union[str, Path]) -> Path:
        """Render a publication-grade overnight diagnostic report (Welch spectrogram, optional
        hypnogram, and Salience Enrichment Ratio SER(t) trajectory) for a custom recording."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        t_hours = np.arange(result.n_valid_epochs_used, dtype=np.float32) * (30.0 / 3600.0)

        n_rows = 3 if result.has_stage_annotations else 2
        ratios = [1.3, 0.75, 1.1] if result.has_stage_annotations else [1.35, 1.15]
        fig, axes = plt.subplots(n_rows, 1, figsize=(10.5, 6.2 if n_rows == 3 else 4.9), sharex=True, gridspec_kw={"height_ratios": ratios})

        title_age = f"Predicted Brain Age = {result.predicted_brain_age_yr:.2f} yr"
        if result.num_ensemble_members > 1:
            title_age += f" (±{result.ensemble_seed_std_yr:.2f} SD across {result.num_ensemble_members} seeds)"
        if result.chronological_age_yr is not None and result.bag_adj_yr is not None:
            title_age += f" | Chron. Age = {result.chronological_age_yr:.2f} yr | BAG_adj = {result.bag_adj_yr:+.2f} yr"

        fig.suptitle(
            f"{result.recording_id} — {result.model_display_name} ({result.derivation_used}, {result.native_sfreq_hz:.0f} Hz)\n{title_age}",
            fontsize=10.5,
            fontweight="bold",
            color="#154360",
            y=0.98,
        )

        # Panel 1: C4-M1 Welch Log10 Spectrogram
        ax0 = axes[0]
        im = ax0.imshow(
            result.log_psd_window.T,
            aspect="auto",
            origin="lower",
            extent=[0.0, float(t_hours[-1]) if len(t_hours) else 1.0, float(SPEC_FREQS[0]), float(SPEC_FREQS[-1])],
            cmap="magma",
            vmin=np.percentile(result.log_psd_window, 5),
            vmax=np.percentile(result.log_psd_window, 97),
        )
        ax0.set_ylabel("Freq (Hz)", fontsize=9)
        ax0.set_title("a  Single-Channel C4–M1 Welch Log10-PSD Spectrogram (0.5–32.0 Hz)", loc="left", fontsize=9.5, fontweight="bold")
        cbar = fig.colorbar(im, ax=ax0, pad=0.012, aspect=18)
        cbar.set_label("log10(uV²/Hz)", fontsize=8)

        # Optional Panel 2: Hypnogram
        if result.has_stage_annotations:
            ax_h = axes[1]
            y_map = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0}
            hy = np.array([y_map.get(int(s), np.nan) for s in result.stages_window], dtype=float)
            ax_h.step(t_hours, hy, where="post", color="#1b4f72", linewidth=1.25)
            ax_h.set_yticks([0, 1, 2, 3, 4])
            ax_h.set_yticklabels(["N3", "N2", "N1", "REM", "Wake"], fontsize=8.5)
            ax_h.set_ylim(-0.4, 4.4)
            ax_h.grid(axis="y", linestyle=":", alpha=0.5)
            ax_h.set_title("b  Input Sleep Stage Hypnogram", loc="left", fontsize=9.5, fontweight="bold")
            ax_s = axes[2]
            ser_panel_letter = "c"
        else:
            ax_s = axes[1]
            ser_panel_letter = "b"

        # Bottom Panel: Terminal Salience Enrichment Ratio SER(t)
        ax_s.plot(t_hours, result.salience_ser, color="#0e6655", linewidth=1.0, alpha=0.88, label="Epoch SER(t)")
        ax_s.fill_between(t_hours, 0.0, result.salience_ser, color="#117864", alpha=0.22)
        ax_s.axhline(1.0, color="#922b21", linestyle="--", linewidth=1.0, label="Uniform pooling (1.00x)")
        ax_s.set_ylabel("SER (× uniform)", fontsize=9)
        ax_s.set_xlabel("Active Recording Progression (Hours)", fontsize=9.5)
        ax_s.set_title(
            f"{ser_panel_letter}  Terminal Salience Gate Enrichment Ratio (SER_t = L · alpha_t)",
            loc="left",
            fontsize=9.5,
            fontweight="bold",
        )
        ax_s.legend(loc="upper right", fontsize=8, frameon=True)
        ax_s.grid(alpha=0.3, linestyle=":")

        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(out_p, dpi=300)
        plt.close(fig)
        return out_p
