#!/usr/bin/env python3
"""
Step 1 (100% LOCAL HARD-DRIVE EDITION — Data Harmonization & Privacy Isolation):
Processes raw polysomnographic EDF waveforms, NSRR XML annotations, and clinical CSV tables
across SHHS (Visits 1 & 2), MESA (Exam 5), and the randomized ABC Trial (Baseline & Month 9)
directly on your local hard drive (zero cloud upload, zero external network calls).

Privacy & NSRR Governance Architecture:
  - Writes ONLY anonymized numeric biomarkers (surrogate keys `rec_000000`, `subj_000001`)
    and 64-bin C4-M1 Welch log10-PSD sequences (`float16` `.npz`) into `--out-dir`
    (default: `<root>/processed_brain_age/`).
  - Isolates original NSRR identifiers (`nsrrid`, `mesaid`, raw file paths) strictly inside
    `--private-dir` (default: `<root>/private_keys/`), enforcing distinct physical directories
    so downstream modeling (`step2`) and plotting (`step3`) never touch raw identifiers.
"""

import argparse
import json
import math
import os
import re
import sys
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

# Default root folder on local external/internal hard drive
PSG_ROOT = Path("/Volumes/My Passport/PSG SleepData Datasets")

# Standardized AASM 5-class sleep stage mapping (Rechtschaffen-Kales N4 merged into N3)
STAGE_MAP = {
    "Wake|0": 0,
    "Stage 1 sleep|1": 1,
    "Stage 2 sleep|2": 2,
    "Stage 3 sleep|3": 3,
    "Stage 4 sleep|4": 3,
    "REM sleep|5": 4,
}

# Canonical EEG frequency bands (Hz) for the 40 tabular sleep biomarkers
FREQ_BANDS = {
    "slow_osc": (0.5, 1.0),
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma_spindle": (11.0, 16.0),
    "beta": (16.0, 30.0),
}

# Fixed 64-bin frequency grid (0.5 Hz to 32.0 Hz at 0.5 Hz resolution)
SPEC_FREQS = np.linspace(0.5, 32.0, 64, dtype=np.float32)


def list_edf_files(folder: Path) -> List[Path]:
    """List valid .edf files using os.listdir to bypass macOS FUSE/NTFS scandir quirks."""
    if not folder.exists():
        return []
    return [
        folder / name
        for name in sorted(os.listdir(folder))
        if not name.startswith((".", "._")) and name.lower().endswith(".edf")
    ]


def find_csv_flexible(search_roots: List[Path], pattern_regex: str) -> Optional[Path]:
    """Locate the latest matching clinical CSV across candidate folders (excluding 'archive/')."""
    rx = re.compile(pattern_regex, re.IGNORECASE)
    matches: List[Path] = []
    skip_dirs = {
        "archive",
        "edfs",
        "polysomnography",
        "actigraphy",
        "annotations-events-nsrr",
        "annotations-events-profusion",
        "annotations-rpoints",
        "sequences",
    }
    for base in search_roots:
        if not base.exists():
            continue
        for cur_root, dirs, files in os.walk(str(base)):
            dirs[:] = [d for d in dirs if d.lower() not in skip_dirs and not d.startswith((".", "._"))]
            for fname in files:
                if not fname.startswith((".", "._")) and rx.search(fname):
                    matches.append(Path(cur_root) / fname)
    return sorted(matches)[-1] if matches else None


def build_abc_manifest(abc_root: Path) -> pd.DataFrame:
    """Match EDF + NSRR XML + clinical CSVs for ABC (baseline & month09 off-CPAP)."""
    ds_dir = abc_root / "datasets"
    harm_path = find_csv_flexible([ds_dir], r"abc-baseline-harmonized.*\.csv$")
    base_path = find_csv_flexible([ds_dir], r"abc-baseline-dataset.*\.csv$")
    m09_path = find_csv_flexible([ds_dir], r"abc-month09-dataset.*\.csv$")

    harm_df = pd.read_csv(harm_path) if harm_path else pd.DataFrame()
    base_df = pd.read_csv(base_path) if base_path else pd.DataFrame()
    m09_df = pd.read_csv(m09_path) if m09_path else pd.DataFrame()

    harm_idx = harm_df.set_index("nsrrid").to_dict("index") if not harm_df.empty else {}
    base_idx = base_df.set_index("nsrrid").to_dict("index") if not base_df.empty else {}
    m09_idx = m09_df.set_index("nsrrid").to_dict("index") if not m09_df.empty else {}

    records = []
    for visit_name, visit_num, age_offset, clin_idx in [
        ("baseline", 1, 0.0, base_idx),
        ("month09", 2, 0.75, m09_idx),
    ]:
        edf_dir = abc_root / "polysomnography" / "edfs" / visit_name
        xml_dir = abc_root / "polysomnography" / "annotations-events-nsrr" / visit_name

        for edf_p in list_edf_files(edf_dir):
            m = re.search(r"(\d+)\.edf$", edf_p.name, re.IGNORECASE)
            if not m:
                continue
            nsrrid = int(m.group(1))
            xml_name = re.sub(r"\.edf$", "-nsrr.xml", edf_p.name, flags=re.IGNORECASE)
            xml_p = xml_dir / xml_name
            if not xml_p.exists():
                continue

            h_row = harm_idx.get(nsrrid, {})
            c_row = clin_idx.get(nsrrid, {})
            base_age = h_row.get("nsrr_age", np.nan)
            age = float(base_age) + age_offset if pd.notna(base_age) else np.nan
            bmi = c_row.get("bmi", h_row.get("nsrr_bmi", np.nan))
            # Harmonized NSRR AHI >= 3% oxygen desaturation (nsrr_ahi_hp3u / ahi_ap0uhp3x3u_f1t1)
            ahi = c_row.get("ahi_ap0uhp3x3u_f1t1", h_row.get("nsrr_ahi_hp3u", np.nan))

            records.append({
                "cohort": "ABC",
                "subject_uid": f"ABC_{nsrrid}",
                "nsrrid": nsrrid,
                "visit": visit_name,
                "visit_num": visit_num,
                "age": age,
                "sex": str(h_row.get("nsrr_sex", "")).lower(),
                "race": str(h_row.get("nsrr_race", "")).lower(),
                "bmi": bmi,
                "ahi": ahi,
                "treatment_arm": c_row.get("rand_treatmentarm", np.nan),
                "ess_total": c_row.get("ess_total", np.nan),
                "has_baseline_cvd": 0,
                "cvd_death": np.nan,
                "censdate_days": np.nan,
                "edf_path": str(edf_p),
                "xml_path": str(xml_p),
            })
    return pd.DataFrame(records)


def build_mesa_manifest(mesa_root: Path) -> pd.DataFrame:
    """Match available EDFs + NSRR XMLs + harmonized CSV for MESA Sleep Exam 5."""
    harm_path = find_csv_flexible([mesa_root / "datasets"], r"mesa-sleep-harmonized-dataset.*\.csv$")
    harm_df = pd.read_csv(harm_path) if harm_path else pd.DataFrame()
    id_col = "nsrrid" if "nsrrid" in harm_df.columns else "mesaid"
    harm_idx = harm_df.set_index(id_col).to_dict("index") if not harm_df.empty else {}

    edf_dir = mesa_root / "polysomnography" / "edfs"
    xml_dir = mesa_root / "polysomnography" / "annotations-events-nsrr"

    records = []
    for edf_p in list_edf_files(edf_dir):
        m = re.search(r"mesa-sleep-(\d+)\.edf$", edf_p.name, re.IGNORECASE)
        if not m:
            continue
        nsrrid = int(m.group(1))
        xml_name = re.sub(r"\.edf$", "-nsrr.xml", edf_p.name, flags=re.IGNORECASE)
        xml_p = xml_dir / xml_name
        if not xml_p.exists():
            continue

        h_row = harm_idx.get(nsrrid, {})
        records.append({
            "cohort": "MESA",
            "subject_uid": f"MESA_{nsrrid:04d}",
            "nsrrid": nsrrid,
            "visit": "exam5",
            "visit_num": 1,
            "age": h_row.get("nsrr_age", np.nan),
            "sex": str(h_row.get("nsrr_sex", "")).lower(),
            "race": str(h_row.get("nsrr_race", "")).lower(),
            "bmi": h_row.get("nsrr_bmi", np.nan),
            "ahi": h_row.get("nsrr_ahi_hp3u", np.nan),
            "treatment_arm": np.nan,
            "ess_total": np.nan,
            "has_baseline_cvd": 0,
            "cvd_death": np.nan,
            "censdate_days": np.nan,
            "edf_path": str(edf_p),
            "xml_path": str(xml_p),
        })
    return pd.DataFrame(records)


def build_shhs_manifest(shhs_root: Path, psg_root: Path) -> pd.DataFrame:
    """Match EDF + NSRR XML + clinical/CVD CSVs for SHHS1 and SHHS2."""
    search_dirs = [shhs_root / "datasets", shhs_root / "shhs" / "datasets", shhs_root, psg_root]
    harm_path = find_csv_flexible(search_dirs, r"shhs-harmonized-dataset.*\.csv$")
    s1_raw_path = find_csv_flexible(search_dirs, r"shhs1-dataset.*\.csv$")
    s2_raw_path = find_csv_flexible(search_dirs, r"shhs2-dataset.*\.csv$")
    cvd_path = find_csv_flexible(search_dirs, r"shhs-cvd-summary-dataset.*\.csv$")

    harm_idx: Dict[Tuple[int, int], dict] = {}
    if harm_path:
        print(f"  [SHHS] Loaded harmonized table: {harm_path}")
        harm_df = pd.read_csv(harm_path, low_memory=False)
        v_col = "visitnumber" if "visitnumber" in harm_df.columns else "nsrr_visit"
        for _, row in harm_df.iterrows():
            if pd.notna(row.get("nsrrid")) and pd.notna(row.get(v_col)):
                harm_idx[(int(row["nsrrid"]), int(row[v_col]))] = row.to_dict()
    else:
        for v_num, r_path, age_col, bmi_col in [
            (1, s1_raw_path, "age_s1", "bmi_s1"),
            (2, s2_raw_path, "age_s2", "bmi_s2"),
        ]:
            if r_path:
                print(f"  [SHHS] Loaded raw visit {v_num} table: {r_path}")
                rdf = pd.read_csv(r_path, low_memory=False)
                for _, row in rdf.iterrows():
                    if pd.notna(row.get("nsrrid")):
                        # Prefer rdi3p (exact underlying source of nsrr_ahi_hp3u) in raw fallback
                        raw_ahi = row.get("rdi3p", row.get("ahi_a0h3a", np.nan))
                        harm_idx[(int(row["nsrrid"]), v_num)] = {
                            "nsrr_age": row.get(age_col, np.nan),
                            "nsrr_sex": "male" if row.get("gender") == 1 else ("female" if row.get("gender") == 2 else ""),
                            "nsrr_race": str(row.get("race", "")),
                            "nsrr_bmi": row.get(bmi_col, np.nan),
                            "nsrr_ahi_hp3u": raw_ahi,
                        }
        if not harm_idx:
            print(
                "  [WARNING] SHHS clinical CSVs not found! Place 'shhs-harmonized-dataset-*.csv' "
                "inside 'SHHS Dataset/datasets/' so SHHS ages are populated."
            )

    cvd_idx: Dict[int, dict] = {}
    if cvd_path:
        print(f"  [SHHS] Loaded CVD outcomes table: {cvd_path}")
        cvd_df = pd.read_csv(cvd_path, low_memory=False)
        if "nsrrid" in cvd_df.columns:
            cvd_idx = cvd_df.set_index("nsrrid").to_dict("index")

    records = []
    for visit_name, visit_num, xml_subfolders in [
        ("shhs1", 1, ["shhs1 annotation", "shhs1"]),
        ("shhs2", 2, ["shhs2 annotation", "shhs2"]),
    ]:
        edf_dir = shhs_root / "edfs" / visit_name
        xml_dir = next(
            (
                shhs_root / "annotations-events-nsrr" / c
                for c in xml_subfolders
                if (shhs_root / "annotations-events-nsrr" / c).exists()
            ),
            None,
        )
        if xml_dir is None:
            continue

        for edf_p in list_edf_files(edf_dir):
            m = re.search(r"(\d+)\.edf$", edf_p.name, re.IGNORECASE)
            if not m:
                continue
            nsrrid = int(m.group(1))
            xml_name = re.sub(r"\.edf$", "-nsrr.xml", edf_p.name, flags=re.IGNORECASE)
            xml_p = xml_dir / xml_name
            if not xml_p.exists():
                continue

            h_row = harm_idx.get((nsrrid, visit_num), {})
            c_row = cvd_idx.get(nsrrid, {})
            prev_cvd = int(
                any(
                    c_row.get(k, 0) == 1
                    for k in ("prev_mi", "prev_mip", "prev_stk", "prev_chf", "prev_ang", "prev_proc")
                    if k in c_row and pd.notna(c_row.get(k))
                )
            )
            shhs_age = h_row.get("nsrr_age", np.nan)
            if pd.isna(shhs_age) and str(h_row.get("nsrr_age_gt89", "")).strip().lower() == "yes":
                shhs_age = 90.0
            if pd.isna(shhs_age) and visit_num == 1 and pd.notna(c_row.get("age_s1")):
                shhs_age = float(c_row["age_s1"])

            records.append({
                "cohort": "SHHS",
                "subject_uid": f"SHHS_{nsrrid}",
                "nsrrid": nsrrid,
                "visit": visit_name,
                "visit_num": visit_num,
                "age": shhs_age,
                "sex": str(h_row.get("nsrr_sex", "")).lower(),
                "race": str(h_row.get("nsrr_race", "")).lower(),
                "bmi": h_row.get("nsrr_bmi", np.nan),
                "ahi": h_row.get("nsrr_ahi_hp3u", np.nan),
                "treatment_arm": np.nan,
                "ess_total": np.nan,
                "has_baseline_cvd": prev_cvd,
                "cvd_death": c_row.get("vital", c_row.get("cvd_dth", np.nan)),
                "censdate_days": c_row.get("censdate", np.nan),
                "edf_path": str(edf_p),
                "xml_path": str(xml_p),
            })
    return pd.DataFrame(records)


def parse_nsrr_xml_epochs(
    xml_path: Path, n_epochs_signal: int, epoch_sec: int = 30
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Extract 30-second sleep stages and per-epoch respiratory/arousal/desaturation event counts."""
    stages = np.full(n_epochs_signal, -1, dtype=np.int8)
    events = {
        "respiratory": np.zeros(n_epochs_signal, dtype=np.int16),
        "arousal": np.zeros(n_epochs_signal, dtype=np.int16),
        "desat": np.zeros(n_epochs_signal, dtype=np.int16),
    }
    if n_epochs_signal == 0:
        return stages, events

    tree = ET.parse(xml_path)
    root = tree.getroot()

    for ev in root.findall(".//ScoredEvent"):
        econcept = (ev.findtext("EventConcept") or "").strip()
        try:
            start = float(ev.findtext("Start") or 0.0)
            dur = float(ev.findtext("Duration") or 0.0)
        except ValueError:
            continue

        ep_start = max(0, int(round(start / epoch_sec)))
        ep_end = min(n_epochs_signal, int(round((start + dur) / epoch_sec)))

        if econcept in STAGE_MAP:
            stages[ep_start:ep_end] = STAGE_MAP[econcept]
        else:
            low_c = econcept.lower()
            ep_idx = min(n_epochs_signal - 1, max(0, int(start // epoch_sec)))
            if "apnea" in low_c or "hypopnea" in low_c:
                events["respiratory"][ep_idx] += 1
            elif "arousal" in low_c:
                events["arousal"][ep_idx] += 1
            elif "desaturation" in low_c:
                events["desat"][ep_idx] += 1

    return stages, events


def normalize_to_physiological_uv(sig: np.ndarray) -> np.ndarray:
    """Safeguard against EDF header unit mismatches (mV vs uV in Compumedics exports)."""
    nonzero = np.abs(sig[sig != 0])
    if len(nonzero) == 0:
        return sig
    med_abs = float(np.median(nonzero))
    if med_abs > 1000.0:
        sig = sig / 1000.0
    elif 0.0 < med_abs < 0.05:
        sig = sig * 1000.0
    return sig


def read_edf_channels_pure_numpy(edf_path: Path, requested_channels: List[str]) -> Dict[str, Tuple[np.ndarray, float]]:
    """
    Fast, zero-MNE binary EDF reader using pure NumPy POSIX reads (safe on all FUSE/NTFS/APFS drives).
    Reads only the requested channel columns and converts physical values to microvolts (uV).
    """
    file_size = edf_path.stat().st_size
    with open(edf_path, "rb") as f:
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

        upper_map = {lbl.upper(): idx for idx, lbl in enumerate(labels)}
        matched_indices = {}
        for req in requested_channels:
            if req.upper() in upper_map:
                matched_indices[req] = upper_map[req.upper()]

        if not matched_indices:
            raise ValueError(f"None of {requested_channels} found in EDF channels: {labels}")

        f.seek(hdr_bytes)
        raw_bytes = f.read(num_records * total_spr * 2)

    all_int16 = np.frombuffer(raw_bytes, dtype="<i2").reshape(num_records, total_spr)
    offsets = np.cumsum([0] + spr[:-1])

    results: Dict[str, Tuple[np.ndarray, float]] = {}
    for req, idx in matched_indices.items():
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
        results[req] = (phys, sfreq)

    return results


def load_harmonized_eeg_c4m1(edf_path: Path, cohort: str, target_sfreq: int = 100) -> np.ndarray:
    """
    Extract homologous C4-M1 EEG across ABC, MESA, and SHHS using pure NumPy + SciPy,
    zero-phase bandpass filtered 0.3-35 Hz and polyphase resampled to 100 Hz.
    """
    if cohort == "ABC":
        ch_data = read_edf_channels_pure_numpy(edf_path, ["C4", "M1", "C3", "M2", "C4-M1"])
        if "C4" in ch_data and "M1" in ch_data:
            c4_m1 = ch_data["C4"][0] - ch_data["M1"][0]
            sfreq = ch_data["C4"][1]
        elif "C4-M1" in ch_data:
            c4_m1, sfreq = ch_data["C4-M1"]
        elif "C3" in ch_data and "M2" in ch_data:
            c4_m1 = ch_data["C3"][0] - ch_data["M2"][0]
            sfreq = ch_data["C3"][1]
        else:
            raise ValueError(f"ABC recording missing C4+M1 pair: found {list(ch_data.keys())}")

    elif cohort == "MESA":
        ch_data = read_edf_channels_pure_numpy(edf_path, ["EEG3", "C4-M1", "EEG2", "EEG1"])
        for cand in ("EEG3", "C4-M1", "EEG2", "EEG1"):
            if cand in ch_data:
                c4_m1, sfreq = ch_data[cand]
                break

    elif cohort == "SHHS":
        ch_data = read_edf_channels_pure_numpy(edf_path, ["EEG", "C4-A1", "C4-M1", "EEG(sec)", "EEG2", "C3-A2"])
        for cand in ("EEG", "C4-A1", "C4-M1", "EEG(sec)", "EEG2", "C3-A2"):
            if cand in ch_data:
                c4_m1, sfreq = ch_data[cand]
                break
    else:
        raise ValueError(f"Unsupported cohort: {cohort}")

    c4_m1 = np.nan_to_num(c4_m1, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    nyq = 0.5 * sfreq
    hi_cut = min(35.0, nyq * 0.92)
    sos = butter(4, [0.3, hi_cut], btype="bandpass", fs=sfreq, output="sos")
    filtered = sosfiltfilt(sos, c4_m1)

    fs_int = max(50, int(round(sfreq)))
    if fs_int != target_sfreq:
        g = math.gcd(target_sfreq, fs_int)
        filtered = resample_poly(filtered, target_sfreq // g, fs_int // g)

    filtered = normalize_to_physiological_uv(filtered)
    return np.clip(filtered.astype(np.float32), -500.0, 500.0)


def extract_epoch_spectrogram_and_tabular(
    epochs_uv: np.ndarray,
    stages: np.ndarray,
    resp_ev: np.ndarray,
    arousal_ev: np.ndarray,
    desat_ev: np.ndarray,
    sfreq: int = 100,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Compute:
      1) Per-epoch 64-bin log10 Welch PSD sequence (n_epochs, 64) in float16 (~70 KB/night).
      2) All 40 stage-specific spectral + macro-architecture tabular sleep biomarkers.
    """
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    freqs, psd = welch(epochs_uv, fs=sfreq, nperseg=min(4 * sfreq, epochs_uv.shape[1]), axis=-1)

    log_psd_raw = np.log10(np.maximum(psd, 1e-8))
    epoch_spec_64 = np.vstack([np.interp(SPEC_FREQS, freqs, row) for row in log_psd_raw]).astype(np.float16)

    feats: Dict[str, float] = {}
    valid_sleep = np.isin(stages, [1, 2, 3, 4])
    tst_epochs = int(valid_sleep.sum())
    scored_epochs = int((stages >= 0).sum())
    tst_hours = max(1e-6, (tst_epochs * 30.0) / 3600.0)

    feats["tst_minutes"] = tst_epochs * 0.5
    feats["sleep_efficiency"] = float(tst_epochs / max(1, scored_epochs))
    feats["waso_minutes"] = float((stages == 0).sum() * 0.5)
    feats["arousal_index_calc"] = float(arousal_ev[valid_sleep].sum() / tst_hours) if tst_epochs > 0 else 0.0
    feats["resp_index_calc"] = float(resp_ev[valid_sleep].sum() / tst_hours) if tst_epochs > 0 else 0.0
    feats["desat_index_calc"] = float(desat_ev[valid_sleep].sum() / tst_hours) if tst_epochs > 0 else 0.0

    scored_seq = stages[stages >= 0]
    transitions = int(np.sum(scored_seq[1:] != scored_seq[:-1])) if len(scored_seq) > 1 else 0
    feats["stage_transition_rate"] = float(transitions / max(1, len(scored_seq) - 1))

    for st_code, st_name in [(0, "W"), (1, "N1"), (2, "N2"), (3, "N3"), (4, "REM")]:
        cnt = int((stages == st_code).sum())
        denom = max(1, tst_epochs) if st_code > 0 else max(1, scored_epochs)
        feats[f"pct_{st_name}"] = float(cnt / denom)

    total_mask = (freqs >= 0.5) & (freqs <= 30.0)
    total_pow = trapz_fn(psd[:, total_mask], freqs[total_mask], axis=-1) + 1e-12

    for st_code, st_name in [(1, "N1"), (2, "N2"), (3, "N3"), (4, "REM")]:
        idx = np.where(stages == st_code)[0]
        if len(idx) == 0:
            for bname in FREQ_BANDS:
                feats[f"relpow_{bname}_{st_name}"] = np.nan
            feats[f"delta_alpha_ratio_{st_name}"] = np.nan
            continue
        band_medians = {}
        for bname, (flo, fhi) in FREQ_BANDS.items():
            bmask = (freqs >= flo) & (freqs < fhi)
            bpow = trapz_fn(psd[idx][:, bmask], freqs[bmask], axis=-1)
            med_val = float(np.median(bpow / total_pow[idx]))
            feats[f"relpow_{bname}_{st_name}"] = med_val
            band_medians[bname] = med_val
        feats[f"delta_alpha_ratio_{st_name}"] = float(
            band_medians["delta"] / max(1e-8, band_medians["alpha"])
        )

    # Flag legacy sleep/wake-only default-N2 signature (0% N1, N3, REM and 0 scored arousals)
    feats["is_default_n2_only"] = int(
        feats["pct_N1"] == 0.0
        and feats["pct_N3"] == 0.0
        and feats["pct_REM"] == 0.0
        and feats["arousal_index_calc"] == 0.0
    )

    return epoch_spec_64, feats


def process_recording_worker(
    row: dict, anon_id: str, anon_subj: str, seq_dir: Path, target_sfreq: int = 100
) -> dict:
    """Process one recording into a ~70 KB anonymized sequence .npz + 40 tabular biomarkers."""
    edf_p = Path(row["edf_path"])
    xml_p = Path(row["xml_path"])
    cohort = row["cohort"]

    eeg_1d = load_harmonized_eeg_c4m1(edf_p, cohort=cohort, target_sfreq=target_sfreq)
    epoch_len = target_sfreq * 30
    n_epochs = len(eeg_1d) // epoch_len
    if n_epochs < 40:
        raise ValueError(f"Recording too short ({n_epochs} epochs)")

    epochs_uv = eeg_1d[: n_epochs * epoch_len].reshape(n_epochs, epoch_len)
    stages, events = parse_nsrr_xml_epochs(xml_p, n_epochs_signal=n_epochs, epoch_sec=30)

    sleep_idx = np.where(stages > 0)[0]
    if len(sleep_idx) < 20:
        raise ValueError("Insufficient scored sleep epochs (<10 min)")

    first_s = max(0, int(sleep_idx[0]) - 60)
    last_s = min(n_epochs, int(sleep_idx[-1]) + 61)
    epochs_uv = epochs_uv[first_s:last_s]
    stages = stages[first_s:last_s]
    resp_ev = events["respiratory"][first_s:last_s]
    arousal_ev = events["arousal"][first_s:last_s]
    desat_ev = events["desat"][first_s:last_s]

    epoch_spec_64, spec_feats = extract_epoch_spectrogram_and_tabular(
        epochs_uv, stages, resp_ev, arousal_ev, desat_ev, sfreq=target_sfreq
    )

    npz_name = f"{anon_id}.npz"
    np.savez_compressed(
        seq_dir / npz_name,
        log_psd=epoch_spec_64,
        stages=stages.astype(np.int8),
        events=np.stack([resp_ev, arousal_ev, desat_ev], axis=-1).astype(np.int8),
    )

    public_rec = {
        "anon_id": anon_id,
        "anon_subject": anon_subj,
        "cohort": cohort,
        "visit": row["visit"],
        "visit_num": row["visit_num"],
        "age": row["age"],
        "sex": row["sex"],
        "race": row["race"],
        "bmi": row["bmi"],
        "ahi": row["ahi"],
        "treatment_arm": row["treatment_arm"],
        "ess_total": row["ess_total"],
        "has_baseline_cvd": row["has_baseline_cvd"],
        "cvd_death": row["cvd_death"],
        "censdate_days": row["censdate_days"],
        "n_epochs": int(len(stages)),
        "seq_file": npz_name,
        **spec_feats,
    }
    private_rec = {
        "anon_id": anon_id,
        "anon_subject": anon_subj,
        "cohort": cohort,
        "subject_uid": row["subject_uid"],
        "nsrrid": row["nsrrid"],
        "visit": row["visit"],
        "edf_path": row["edf_path"],
    }
    return {"public": public_rec, "private": private_rec}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 1 (100% Local Hard-Drive): Harmonize SHHS, MESA, and ABC into anonymized local C4-M1 tensors."
    )
    parser.add_argument("--root", type=str, default=str(PSG_ROOT), help="Local root folder containing SHHS, MESA, and ABC")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="",
        help="Anonymized local output folder (defaults to <root>/processed_brain_age)",
    )
    parser.add_argument(
        "--private-dir",
        type=str,
        default="",
        help="Local-only identity vault storing original nsrrid/mesaid mapping (defaults to <root>/private_keys)",
    )
    parser.add_argument("--cohorts", nargs="+", default=["ABC", "MESA", "SHHS"], choices=["ABC", "MESA", "SHHS"])
    parser.add_argument("--limit-per-cohort", type=int, default=0, help="Pilot limit per cohort (0 = process all)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1), help="Parallel CPU workers")
    parser.add_argument("--resume", action="store_true", help="Skip EDF recordings already processed in earlier runs")
    parser.add_argument(
        "--create-archive",
        action="store_true",
        help="Optional: also create a compressed .tar.gz backup archive (disabled by default for fast local disk use)",
    )
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (root / "processed_brain_age")
    priv_dir = Path(args.private_dir).expanduser().resolve() if args.private_dir else (root / "private_keys")
    seq_dir = out_dir / "sequences"

    if out_dir.resolve() == priv_dir.resolve():
        raise ValueError("--out-dir and --private-dir must be distinct folders to isolate private subject IDs.")

    out_dir.mkdir(parents=True, exist_ok=True)
    seq_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)

    print("[STEP 1 - LOCAL DATA PROCESSING]")
    print(f"  - Raw NSRR dataset root      : {root}")
    print(f"  - Anonymized local data dir  : {out_dir}")
    print(f"  - Isolated private key vault : {priv_dir}")

    print("\n[1/2] Building cross-cohort clinical + PSG manifest...")
    dfs = []
    if "ABC" in args.cohorts:
        dfs.append(build_abc_manifest(root / "abc"))
    if "MESA" in args.cohorts:
        dfs.append(build_mesa_manifest(root / "mesa"))
    if "SHHS" in args.cohorts:
        dfs.append(build_shhs_manifest(root / "SHHS Dataset", root))

    non_empty = [d for d in dfs if not d.empty]
    if not non_empty:
        print(f"[ERROR] No matched EDF + XML recordings found under '{root}'. Check --root path.")
        sys.exit(1)

    manifest = pd.concat(non_empty, ignore_index=True)
    manifest.to_csv(priv_dir / "master_raw_manifest.csv", index=False)

    for (coh, vis), grp in manifest.groupby(["cohort", "visit"]):
        age_avail = int(grp["age"].notna().sum())
        print(f"  - {coh} ({vis}): {len(grp):,} matched EDF+XML pairs | Age populated: {age_avail:,}/{len(grp):,}")

    if args.limit_per_cohort > 0:
        sampled_uids = []
        for _, grp in manifest.groupby("cohort"):
            uids = grp["subject_uid"].drop_duplicates().head(args.limit_per_cohort)
            sampled_uids.extend(uids.tolist())
        manifest = manifest[manifest["subject_uid"].isin(set(sampled_uids))].reset_index(drop=True)
        print(f"  -> Pilot mode (--limit-per-cohort {args.limit_per_cohort}): selected {len(manifest)} recordings.")

    subj_map_path = priv_dir / "subject_uid_to_anon.json"
    subj_map: Dict[str, str] = json.loads(subj_map_path.read_text()) if subj_map_path.exists() else {}
    for suid in manifest["subject_uid"].unique():
        if suid not in subj_map:
            subj_map[suid] = f"subj_{len(subj_map) + 1:06d}"
    subj_map_path.write_text(json.dumps(subj_map, indent=2))

    pub_csv = out_dir / "harmonized_brain_age_features.csv"
    priv_csv = priv_dir / "private_subject_id_map.csv"

    existing_pub, existing_priv = [], []
    done_edfs = set()
    next_rec_idx = 0

    if args.resume and pub_csv.exists() and priv_csv.exists():
        old_pub_df = pd.read_csv(pub_csv)
        old_priv_df = pd.read_csv(priv_csv)
        if "anon_id" in old_pub_df.columns and "edf_path" in old_priv_df.columns:
            manifest_by_edf = manifest.set_index("edf_path").to_dict("index")
            edf_by_anon = old_priv_df.set_index("anon_id")["edf_path"].to_dict()
            clin_cols = (
                "age", "sex", "race", "bmi", "ahi", "treatment_arm",
                "ess_total", "has_baseline_cvd", "cvd_death", "censdate_days",
            )
            refreshed_cnt = 0
            existing_pub = old_pub_df.to_dict("records")
            for rec in existing_pub:
                epath = edf_by_anon.get(rec.get("anon_id"))
                mrow = manifest_by_edf.get(epath)
                if mrow is not None:
                    for col in clin_cols:
                        rec[col] = mrow.get(col, rec.get(col))
                    refreshed_cnt += 1
            existing_priv = old_priv_df.to_dict("records")
            done_edfs = set(old_priv_df["edf_path"].tolist())
            next_rec_idx = len(existing_priv)
            print(
                f"  -> Resume enabled: skipping {len(done_edfs):,} already-processed EDFs "
                f"(refreshed clinical metadata for {refreshed_cnt:,} records)."
            )

    pending_rows = [r.to_dict() for _, r in manifest.iterrows() if r["edf_path"] not in done_edfs]
    print(f"\n[2/2] Extracting 100 Hz C4-M1 spectral sequences & 40 biomarkers for {len(pending_rows):,} recordings ({args.workers} workers)...")

    failures = []
    if pending_rows:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for offset, row_dict in enumerate(pending_rows):
                anon_id = f"rec_{next_rec_idx + offset:06d}"
                anon_subj = subj_map[row_dict["subject_uid"]]
                fut = pool.submit(process_recording_worker, row_dict, anon_id, anon_subj, seq_dir, 100)
                futures[fut] = row_dict["edf_path"]

            for done_cnt, fut in enumerate(as_completed(futures), start=1):
                edf_src = futures[fut]
                try:
                    res = fut.result()
                    existing_pub.append(res["public"])
                    existing_priv.append(res["private"])
                except Exception as exc:
                    failures.append({"edf_path": edf_src, "error": f"{type(exc).__name__}: {exc}"})
                    if len(failures) <= 5:
                        print(f"  [SKIP WARNING] {Path(edf_src).name} -> {type(exc).__name__}: {exc}")

                if done_cnt % 25 == 0 or done_cnt == len(futures):
                    print(f"  Progress: {done_cnt:,}/{len(futures):,} processed ({len(failures)} skipped)")

    if failures:
        fail_csv = priv_dir / "skipped_recordings.csv"
        pd.DataFrame(failures).to_csv(fail_csv, index=False)
        top_errs = Counter(f["error"] for f in failures).most_common(3)
        print(f"  [INFO] Logged {len(failures):,} skipped recording(s) to {fail_csv}. Top reasons: {top_errs}")

    if not existing_pub:
        print("[ERROR] 0 recordings succeeded. Review the [SKIP WARNING] messages above.")
        sys.exit(1)

    pub_df = pd.DataFrame(existing_pub).sort_values("anon_id")
    priv_df = pd.DataFrame(existing_priv).sort_values("anon_id")
    pub_df.to_csv(pub_csv, index=False)
    priv_df.to_csv(priv_csv, index=False)

    if args.create_archive:
        bundle_path = out_dir / "local_brain_age_bundle.tar.gz"
        print(f"\n[OPTIONAL] Creating compressed local backup archive: {bundle_path} ...")
        with tarfile.open(bundle_path, "w:gz") as tar:
            tar.add(pub_csv, arcname="harmonized_brain_age_features.csv")
            for seq_f in pub_df["seq_file"].dropna().unique():
                fp = seq_dir / seq_f
                if fp.exists():
                    tar.add(fp, arcname=f"sequences/{seq_f}")

    print("\n[DONE] Step 1 local data processing complete!")
    print(f"  - Anonymized features & sequences : {out_dir} ({len(pub_df):,} recordings)")
    print(f"  - Private ID vault (KEEP OFFLINE) : {priv_csv}")
    print("  - Next step (compute all results) : python step2_local_compute_all_results.py")


if __name__ == "__main__":
    main()
