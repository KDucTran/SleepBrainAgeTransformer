"""
Universal single-channel sleep EEG (C4-M1) signal conditioning and optional annotation loader
for custom user EDF files, custom bipolar derivations (e.g. C4 - M1), CSV/TSV/TXT hypnograms,
or NSRR/Compumedics XML files.

Matches the exact digital signal processing pipeline of the Nature Aging study:
  - Physical unit normalization to microvolts (uV) + median-amplitude header safeguard
  - 4th-order zero-phase Butterworth bandpass filter (0.3 - 35.0 Hz)
  - Kaiser-windowed FIR polyphase resampling to 100 Hz
  - Artifact clipping to [-500.0, +500.0] uV
  - 30-second non-overlapping epochs -> one-sided Welch PSD (4.0-s Hann window, 50% overlap)
  - Linear interpolation onto 64 bins (0.5 - 32.0 Hz) + log10 compression
"""

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

SPEC_FREQS = np.linspace(0.5, 32.0, 64, dtype=np.float32)

FREQ_BANDS = {
    "slow_osc": (0.5, 1.0),
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma_spindle": (11.0, 16.0),
    "beta": (16.0, 30.0),
}

# Auto-detection priority for single-channel central-mastoid derivations
SINGLE_CHANNEL_CANDIDATES = [
    "C4-M1",
    "C4-A1",
    "EEG C4-M1",
    "EEG C4-A1",
    "EEG-C4-M1",
    "EEG-C4-A1",
    "C4M1",
    "C4A1",
    "EEG3",
    "EEG",
    "C3-M2",
    "C3-A2",
    "EEG C3-M2",
    "EEG C3-A2",
    "EEG(SEC)",
    "EEG2",
    "EEG1",
]

BIPOLAR_PAIR_CANDIDATES = [
    ("C4", "M1"),
    ("C4", "A1"),
    ("EEG C4", "EEG M1"),
    ("EEG C4", "EEG A1"),
    ("C4-REF", "M1-REF"),
    ("C3", "M2"),
    ("C3", "A2"),
]

STAGE_TEXT_TO_CODE = {
    "0": 0, "w": 0, "wake": 0, "awake": 0, "stage 0": 0, "wake|0": 0,
    "1": 1, "n1": 1, "s1": 1, "stage 1": 1, "stage 1 sleep|1": 1, "nrem1": 1,
    "2": 2, "n2": 2, "s2": 2, "stage 2": 2, "stage 2 sleep|2": 2, "nrem2": 2,
    "3": 3, "n3": 3, "s3": 3, "4": 3, "n4": 3, "s4": 3, "sws": 3,
    "stage 3": 3, "stage 4": 3, "stage 3 sleep|3": 3, "stage 4 sleep|4": 3, "nrem3": 3,
    "5": 4, "r": 4, "rem": 4, "stage r": 4, "rem sleep": 4, "rem sleep|5": 4,
    "-1": -1, "u": -1, "unscored": -1, "unknown": -1, "movement": -1, "artifact": -1, "?": -1,
}


def inspect_edf_channels(edf_path: Path) -> List[Dict[str, object]]:
    """Return channel metadata (index, label, physical unit, sampling_rate_hz, duration_sec) from an EDF header."""
    p = Path(edf_path)
    file_size = p.stat().st_size
    with open(p, "rb") as f:
        fixed = f.read(256)
        if len(fixed) < 256:
            raise ValueError(f"{p.name}: EDF header shorter than 256 bytes")
        hdr_bytes = int(fixed[184:192].decode("ascii", errors="ignore").strip())
        num_records = int(fixed[236:244].decode("ascii", errors="ignore").strip() or -1)
        rec_dur = float(fixed[244:252].decode("ascii", errors="ignore").strip() or 1.0)
        ns = int(fixed[252:256].decode("ascii", errors="ignore").strip())
        sh = f.read(ns * 256)
        if len(sh) < ns * 256:
            raise ValueError(f"{p.name}: Truncated EDF signal header")

    labels = [sh[i * 16 : (i + 1) * 16].decode("ascii", errors="ignore").strip() for i in range(ns)]
    units = [sh[96 * ns + i * 8 : 96 * ns + (i + 1) * 8].decode("ascii", errors="ignore").strip() for i in range(ns)]
    spr = [int(sh[216 * ns + i * 8 : 216 * ns + (i + 1) * 8].decode("ascii", errors="ignore").strip()) for i in range(ns)]
    total_spr = sum(spr)
    avail_records = (file_size - hdr_bytes) // (2 * max(1, total_spr))
    if num_records <= 0 or num_records > avail_records:
        num_records = avail_records

    info = []
    for i in range(ns):
        sfreq = (spr[i] / rec_dur) if rec_dur > 0 else float(spr[i])
        info.append({
            "index": i,
            "label": labels[i],
            "unit": units[i],
            "sampling_rate_hz": float(sfreq),
            "duration_sec": float(num_records * rec_dur),
        })
    return info


def read_edf_channels_uv(edf_path: Path, requested_channels: List[str]) -> Dict[str, Tuple[np.ndarray, float]]:
    """Pure-NumPy POSIX 16-bit EDF reader converting physical amplitudes to microvolts (uV)."""
    p = Path(edf_path)
    file_size = p.stat().st_size
    with open(p, "rb") as f:
        fixed = f.read(256)
        if len(fixed) < 256:
            raise ValueError("EDF header shorter than 256 bytes")
        hdr_bytes = int(fixed[184:192].decode("ascii", errors="ignore").strip())
        num_records = int(fixed[236:244].decode("ascii", errors="ignore").strip() or -1)
        rec_dur = float(fixed[244:252].decode("ascii", errors="ignore").strip() or 1.0)
        ns = int(fixed[252:256].decode("ascii", errors="ignore").strip())
        sh = f.read(ns * 256)
        if len(sh) < ns * 256:
            raise ValueError("Truncated EDF signal header")

        labels = [sh[i * 16 : (i + 1) * 16].decode("ascii", errors="ignore").strip() for i in range(ns)]
        units = [sh[96 * ns + i * 8 : 96 * ns + (i + 1) * 8].decode("ascii", errors="ignore").strip() for i in range(ns)]
        pmin = [float(sh[104 * ns + i * 8 : 104 * ns + (i + 1) * 8].decode("ascii", errors="ignore").strip()) for i in range(ns)]
        pmax = [float(sh[112 * ns + i * 8 : 112 * ns + (i + 1) * 8].decode("ascii", errors="ignore").strip()) for i in range(ns)]
        dmin = [float(sh[120 * ns + i * 8 : 120 * ns + (i + 1) * 8].decode("ascii", errors="ignore").strip()) for i in range(ns)]
        dmax = [float(sh[128 * ns + i * 8 : 128 * ns + (i + 1) * 8].decode("ascii", errors="ignore").strip()) for i in range(ns)]
        spr = [int(sh[216 * ns + i * 8 : 216 * ns + (i + 1) * 8].decode("ascii", errors="ignore").strip()) for i in range(ns)]

        total_spr = sum(spr)
        if total_spr <= 0:
            raise ValueError("EDF total samples per record is zero")
        avail_records = (file_size - hdr_bytes) // (2 * total_spr)
        if num_records <= 0 or num_records > avail_records:
            num_records = avail_records
        if num_records <= 0:
            raise ValueError("EDF contains zero complete data records")

        norm_map = {lbl.upper(): idx for idx, lbl in enumerate(labels)}
        matched: Dict[str, int] = {}
        for req in requested_channels:
            if req.upper() in norm_map:
                matched[req] = norm_map[req.upper()]
        if not matched:
            raise ValueError(f"Requested channels {requested_channels} not found in EDF labels: {labels}")

        f.seek(hdr_bytes)
        raw_bytes = f.read(num_records * total_spr * 2)

    all_int16 = np.frombuffer(raw_bytes, dtype="<i2").reshape(num_records, total_spr)
    offsets = np.cumsum([0] + spr[:-1])
    out: Dict[str, Tuple[np.ndarray, float]] = {}
    for req, idx in matched.items():
        dig = all_int16[:, offsets[idx] : offsets[idx] + spr[idx]].reshape(-1).astype(np.float32)
        denom = (dmax[idx] - dmin[idx]) if (dmax[idx] != dmin[idx]) else 1.0
        gain = (pmax[idx] - pmin[idx]) / denom
        phys = (dig - dmin[idx]) * gain + pmin[idx]
        u_low = units[idx].lower()
        if u_low in {"mv", "millivolt", "millivolts"}:
            phys = phys * 1000.0
        elif u_low in {"v", "volt", "volts"}:
            phys = phys * 1e6
        sfreq = (spr[idx] / rec_dur) if rec_dur > 0 else float(spr[idx])
        out[req] = (phys, sfreq)
    return out


def condition_eeg_waveform_to_100hz(
    raw_uv: np.ndarray, sfreq: float, target_sfreq: int = 100
) -> np.ndarray:
    """Apply exact 0.3-35.0 Hz 4th-order zero-phase Butterworth filter, Kaiser polyphase
    resampling to 100 Hz, median-amplitude unit safeguard, and [-500, +500] uV clipping."""
    sig = np.nan_to_num(np.asarray(raw_uv, dtype=np.float64).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if sfreq < 40.0:
        raise ValueError(f"Sampling rate {sfreq} Hz is too low for 0.5-32 Hz sleep EEG analysis (>= 64 Hz required)")
    nyq = 0.5 * float(sfreq)
    hi_cut = min(35.0, nyq * 0.92)
    sos = butter(4, [0.3, hi_cut], btype="bandpass", fs=float(sfreq), output="sos")
    filtered = sosfiltfilt(sos, sig)

    fs_int = max(50, int(round(float(sfreq))))
    if fs_int != target_sfreq:
        g = math.gcd(target_sfreq, fs_int)
        filtered = resample_poly(filtered, target_sfreq // g, fs_int // g)

    nonzero = np.abs(filtered[filtered != 0])
    if len(nonzero) > 0:
        med_abs = float(np.median(nonzero))
        if med_abs > 1000.0:
            filtered = filtered / 1000.0
        elif 0.0 < med_abs < 0.05:
            filtered = filtered * 1000.0

    return np.clip(filtered.astype(np.float32), -500.0, 500.0)


def load_custom_edf_c4m1(
    edf_path: Path,
    channel: Optional[str] = None,
    channel_pos: Optional[str] = None,
    channel_ref: Optional[str] = None,
    target_sfreq: int = 100,
) -> Tuple[np.ndarray, str, float]:
    """Load and condition a single-channel C4-M1 (or custom/auto-detected) EEG trace from any EDF file.
    Returns `(conditioned_100hz_uv, resolved_derivation_label, native_sfreq_hz)`."""
    p = Path(edf_path)
    ch_meta = inspect_edf_channels(p)
    avail_labels = [str(c["label"]) for c in ch_meta]
    upper_to_orig = {lbl.upper(): lbl for lbl in avail_labels}

    if channel_pos and channel_ref:
        ch_data = read_edf_channels_uv(p, [channel_pos, channel_ref])
        if channel_pos not in ch_data or channel_ref not in ch_data:
            raise ValueError(f"Bipolar pair ({channel_pos}, {channel_ref}) not found in EDF channels: {avail_labels}")
        sig_pos, sf_pos = ch_data[channel_pos]
        sig_ref, sf_ref = ch_data[channel_ref]
        if abs(sf_pos - sf_ref) > 1e-3 or len(sig_pos) != len(sig_ref):
            raise ValueError(f"Bipolar channels {channel_pos} and {channel_ref} have mismatched sampling rates")
        raw_uv = sig_pos - sig_ref
        resolved_name = f"{channel_pos} - {channel_ref}"
        native_sfreq = sf_pos
    elif channel:
        ch_data = read_edf_channels_uv(p, [channel])
        raw_uv, native_sfreq = ch_data[channel]
        resolved_name = channel
    else:
        # 1) Prefer digital bipolar C4 - M1 if separate common-referenced C4 and M1 exist without pre-differenced C4-M1
        chosen_single = None
        for cand in SINGLE_CHANNEL_CANDIDATES[:8]:
            if cand.upper() in upper_to_orig:
                chosen_single = upper_to_orig[cand.upper()]
                break

        chosen_pair = None
        if chosen_single is None:
            for pos_c, ref_c in BIPOLAR_PAIR_CANDIDATES:
                if pos_c.upper() in upper_to_orig and ref_c.upper() in upper_to_orig:
                    chosen_pair = (upper_to_orig[pos_c.upper()], upper_to_orig[ref_c.upper()])
                    break

        if chosen_pair is not None:
            ch_data = read_edf_channels_uv(p, [chosen_pair[0], chosen_pair[1]])
            raw_uv = ch_data[chosen_pair[0]][0] - ch_data[chosen_pair[1]][0]
            native_sfreq = ch_data[chosen_pair[0]][1]
            resolved_name = f"{chosen_pair[0]} - {chosen_pair[1]}"
        else:
            if chosen_single is None:
                for cand in SINGLE_CHANNEL_CANDIDATES[8:]:
                    if cand.upper() in upper_to_orig:
                        chosen_single = upper_to_orig[cand.upper()]
                        break
            if chosen_single is None:
                raise ValueError(
                    f"Could not auto-detect C4-M1 / EEG channel in {p.name}. Available channels: {avail_labels}. "
                    f"Pass --channel '<LABEL>' or --channel-pos '<POS>' --channel-ref '<REF>'."
                )
            ch_data = read_edf_channels_uv(p, [chosen_single])
            raw_uv, native_sfreq = ch_data[chosen_single]
            resolved_name = chosen_single

    cond_100hz = condition_eeg_waveform_to_100hz(raw_uv, native_sfreq, target_sfreq=target_sfreq)
    return cond_100hz, resolved_name, float(native_sfreq)


def _parse_nsrr_xml(xml_path: Path, n_epochs: int, epoch_sec: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    stages = np.full(n_epochs, -1, dtype=np.int8)
    events = np.zeros((n_epochs, 3), dtype=np.int16)
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for se in root.iter("ScoredEvent"):
        etype = (se.findtext("EventType") or "").strip()
        econcept = (se.findtext("EventConcept") or "").strip()
        start_txt = se.findtext("Start")
        dur_txt = se.findtext("Duration")
        if start_txt is None or dur_txt is None:
            continue
        start_sec = float(start_txt)
        dur_sec = float(dur_txt)
        low_c = econcept.lower()
        if "stages" in etype.lower() or econcept in {"Wake|0", "Stage 1 sleep|1", "Stage 2 sleep|2", "Stage 3 sleep|3", "Stage 4 sleep|4", "REM sleep|5"}:
            st_code = STAGE_TEXT_TO_CODE.get(low_c, -1)
            if st_code >= 0:
                ep_start = max(0, int(round(start_sec / epoch_sec)))
                ep_end = min(n_epochs, ep_start + max(1, int(round(dur_sec / epoch_sec))))
                stages[ep_start:ep_end] = st_code
        else:
            ep_idx = int(start_sec // epoch_sec)
            if 0 <= ep_idx < n_epochs:
                if any(k in low_c for k in ("apnea", "hypopnea")):
                    events[ep_idx, 0] += 1
                elif "arousal" in low_c:
                    events[ep_idx, 1] += 1
                elif "desaturation" in low_c:
                    events[ep_idx, 2] += 1
    return stages, events


def load_annotations_flexible(
    annotations_path: Path, n_epochs: int, epoch_sec: int = 30
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load per-epoch sleep stages (and optional 3-channel event counts: respiratory, arousal, desat)
    from NSRR/Compumedics `.xml`, or `.csv` / `.tsv` / `.txt` files.
    Returns `(stages_int8 [n_epochs], events_int16_or_None [n_epochs, 3])`."""
    p = Path(annotations_path)
    suf = p.suffix.lower()
    if suf == ".xml":
        st, ev = _parse_nsrr_xml(p, n_epochs=n_epochs, epoch_sec=epoch_sec)
        return st, ev

    if suf in {".txt"}:
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if lines and ("," in lines[0] or "\t" in lines[0]):
            sep = "\t" if "\t" in lines[0] else ","
            df = pd.read_csv(p, sep=sep)
        else:
            codes = [STAGE_TEXT_TO_CODE.get(ln.lower(), -1) for ln in lines]
            arr = np.full(n_epochs, -1, dtype=np.int8)
            m = min(n_epochs, len(codes))
            arr[:m] = np.asarray(codes[:m], dtype=np.int8)
            return arr, None
    else:
        sep = "\t" if suf == ".tsv" else ","
        df = pd.read_csv(p, sep=sep)

    cols_low = {c.lower().strip(): c for c in df.columns}
    stage_col = None
    for cand in ("stage", "sleep_stage", "stages", "label", "hypnogram"):
        if cand in cols_low:
            stage_col = cols_low[cand]
            break
    if stage_col is None:
        stage_col = df.columns[0]

    raw_vals = df[stage_col].astype(str).str.strip().str.lower().tolist()
    mapped = [STAGE_TEXT_TO_CODE.get(v.replace(".0", ""), -1) for v in raw_vals]
    stages = np.full(n_epochs, -1, dtype=np.int8)
    if "epoch" in cols_low:
        ep_idx = df[cols_low["epoch"]].to_numpy(dtype=np.int64)
        for ei, sc in zip(ep_idx, mapped):
            if 0 <= int(ei) < n_epochs:
                stages[int(ei)] = sc
    else:
        m = min(n_epochs, len(mapped))
        stages[:m] = np.asarray(mapped[:m], dtype=np.int8)

    ev_cols = [
        cols_low.get("resp_events") or cols_low.get("respiratory"),
        cols_low.get("arousal_events") or cols_low.get("arousal"),
        cols_low.get("desat_events") or cols_low.get("desat") or cols_low.get("desaturation"),
    ]
    events = None
    if any(c is not None for c in ev_cols):
        events = np.zeros((n_epochs, 3), dtype=np.int16)
        m = min(n_epochs, len(df))
        for j, cname in enumerate(ev_cols):
            if cname is not None:
                events[:m, j] = np.maximum(df[cname].fillna(0).to_numpy(dtype=np.int16)[:m], 0)

    return stages, events


def trim_active_sleep_window(
    epochs_uv: np.ndarray,
    stages: Optional[np.ndarray] = None,
    events: Optional[np.ndarray] = None,
    auto_spectral_trim_when_unstaged: bool = False,
    pad_wake_epochs: int = 60,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Trim leading/trailing wake runs >30 minutes (60 epochs) when sleep stages are provided,
    or optionally trim extreme high-beta/movement recording edges on un-staged raw EDFs."""
    n_total = epochs_uv.shape[0]
    st = np.full(n_total, -1, dtype=np.int8) if stages is None else np.asarray(stages, dtype=np.int8).copy()
    ev = np.zeros((n_total, 3), dtype=np.int16) if events is None else np.asarray(events, dtype=np.int16).copy()

    scored_sleep = np.where(np.isin(st, [1, 2, 3, 4]))[0]
    if len(scored_sleep) >= 20:
        first_e = max(0, int(scored_sleep[0]) - pad_wake_epochs)
        last_e = min(n_total, int(scored_sleep[-1]) + pad_wake_epochs + 1)
        return epochs_uv[first_e:last_e], st[first_e:last_e], ev[first_e:last_e], first_e, last_e

    if auto_spectral_trim_when_unstaged and n_total > 160:
        freqs, psd = welch(epochs_uv, fs=100, nperseg=min(400, epochs_uv.shape[1]), axis=-1)
        delta_p = psd[:, (freqs >= 0.5) & (freqs < 4.5)].mean(axis=-1) + 1e-12
        beta_p = psd[:, (freqs >= 16.0) & (freqs <= 30.0)].mean(axis=-1) + 1e-12
        sleep_like = np.where((delta_p / beta_p) > 2.5)[0]
        if len(sleep_like) >= 40:
            first_e = max(0, int(sleep_like[0]) - pad_wake_epochs)
            last_e = min(n_total, int(sleep_like[-1]) + pad_wake_epochs + 1)
            return epochs_uv[first_e:last_e], st[first_e:last_e], ev[first_e:last_e], first_e, last_e

    return epochs_uv, st, ev, 0, n_total


def extract_welch_log_psd_and_tabular(
    epochs_uv: np.ndarray,
    stages: Optional[np.ndarray] = None,
    events: Optional[np.ndarray] = None,
    sfreq: int = 100,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Extract (n_epochs, 64) float32 log10 Welch PSD tensor + 40 tabular sleep biomarkers."""
    n_ep = epochs_uv.shape[0]
    st = np.full(n_ep, -1, dtype=np.int8) if stages is None else np.asarray(stages, dtype=np.int8)
    ev = np.zeros((n_ep, 3), dtype=np.int16) if events is None else np.asarray(events, dtype=np.int16)

    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    freqs, psd = welch(epochs_uv, fs=sfreq, nperseg=min(4 * sfreq, epochs_uv.shape[1]), axis=-1)
    log_psd_raw = np.log10(np.maximum(psd, 1e-8))
    epoch_spec_64 = np.vstack([np.interp(SPEC_FREQS, freqs, row) for row in log_psd_raw]).astype(np.float32)

    feats: Dict[str, float] = {}
    valid_sleep = np.isin(st, [1, 2, 3, 4])
    tst_epochs = int(valid_sleep.sum())
    scored_epochs = int((st >= 0).sum())
    tst_hours = max(1e-6, (tst_epochs * 30.0) / 3600.0)

    feats["active_window_minutes"] = float(n_ep * 0.5)
    feats["tst_minutes"] = float(tst_epochs * 0.5) if scored_epochs > 0 else float("nan")
    feats["sleep_efficiency"] = float(tst_epochs / max(1, scored_epochs)) if scored_epochs > 0 else float("nan")
    feats["waso_minutes"] = float((st == 0).sum() * 0.5) if scored_epochs > 0 else float("nan")
    feats["arousal_index_calc"] = float(ev[valid_sleep, 1].sum() / tst_hours) if tst_epochs > 0 else float("nan")
    feats["resp_index_calc"] = float(ev[valid_sleep, 0].sum() / tst_hours) if tst_epochs > 0 else float("nan")
    feats["desat_index_calc"] = float(ev[valid_sleep, 2].sum() / tst_hours) if tst_epochs > 0 else float("nan")

    total_mask = (freqs >= 0.5) & (freqs <= 30.0)
    total_pow = trapz_fn(psd[:, total_mask], freqs[total_mask], axis=-1) + 1e-12
    for bname, (flo, fhi) in FREQ_BANDS.items():
        bmask = (freqs >= flo) & (freqs < fhi)
        bpow = trapz_fn(psd[:, bmask], freqs[bmask], axis=-1)
        feats[f"whole_window_median_relpow_{bname}"] = float(np.median(bpow / total_pow))

    return epoch_spec_64, feats
