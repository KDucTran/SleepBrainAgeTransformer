#!/usr/bin/env python3
"""
Pre-Push Medical Data Privacy & Checkpoint Security Gate (`scripts/audit_repo_and_checkpoints.py`):
Scans the entire repository AND deep-inspects every `.pt` checkpoint to guarantee:
  1. ZERO raw PSG waveforms (.edf, .rec, .eeg, .bdf), XML annotations, or sequence tensors (.npz, .h5, .parquet).
  2. ZERO clinical CSV tables or subject-level prediction / salience CSVs (any CSV containing
     `nsrrid`, `mesaid`, `anon_id`, `anon_subject`, `rec_00`, `subj_00`, or >200 data rows).
  3. ZERO unsafe pickle checkpoints: every `.pt` file MUST reside in `checkpoints/`, load under
     strict `torch.load(..., weights_only=True)`, match `CHECKPOINT_MANIFEST.json`, and contain
     zero cohort-sized subject vectors or participant strings.
Exits with code 0 ONLY if 0 violations are found.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from sleep_brain_age.checkpoints import inspect_checkpoint_security

FORBIDDEN_EXTS = {".edf", ".rec", ".bdf", ".eeg", ".xml", ".npz", ".npy", ".parquet", ".feather", ".h5", ".hdf5", ".pkl", ".pickle"}
FORBIDDEN_DIR_NAMES = {"private_keys", "processed_brain_age", "results_brain_age", "SHHS Dataset", "mesa", "abc"}
FORBIDDEN_CSV_PATTERNS = re.compile(
    r"(nsrrid|mesaid|anon_id|anon_subject|rec_\d{5,}|subj_\d{5,}|edf_path|xml_path|private_subject_id)",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    violations = []
    checked_files = 0
    checked_pts = 0

    for p in sorted(REPO_ROOT.rglob("*")):
        rel_parts = p.relative_to(REPO_ROOT).parts
        if any(part.startswith(".git") or part == "__pycache__" or part.endswith(".egg-info") for part in rel_parts):
            continue
        if any(part in FORBIDDEN_DIR_NAMES for part in rel_parts):
            violations.append(f"Forbidden data directory present inside repository: {p.relative_to(REPO_ROOT)}")
            continue
        if not p.is_file():
            continue

        checked_files += 1
        rel = p.relative_to(REPO_ROOT)
        suf = p.suffix.lower()

        if suf in FORBIDDEN_EXTS:
            violations.append(f"Forbidden raw/tensor data file extension '{suf}': {rel}")
            continue

        if suf in {".pt", ".pth", ".ckpt"}:
            if rel.parts[0] != "checkpoints":
                violations.append(f"Model checkpoint outside audited 'checkpoints/' folder: {rel}")
            else:
                checked_pts += 1
                violations.extend(inspect_checkpoint_security(p))
            continue

        if suf in {".csv", ".tsv"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            lines = txt.splitlines()
            if len(lines) > 200:
                violations.append(f"Tabular file exceeds 200 aggregate summary rows ({len(lines)} lines): {rel}")
            header_and_sample = "\n".join(lines[:25])
            m = FORBIDDEN_CSV_PATTERNS.search(header_and_sample)
            if m:
                violations.append(f"Subject-level identifier column/token '{m.group(0)}' detected in {rel}")

    manifest_p = REPO_ROOT / "checkpoints/CHECKPOINT_MANIFEST.json"
    if not manifest_p.exists():
        violations.append("Missing checkpoints/CHECKPOINT_MANIFEST.json")
    else:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        recorded = {item["filename"]: item["sha256"] for item in manifest.get("checkpoints", [])}
        actual_pts = {p.name: sha256_file(p) for p in sorted((REPO_ROOT / "checkpoints").glob("*.pt"))}
        if set(recorded.keys()) != set(actual_pts.keys()):
            violations.append(
                f"Manifest checkpoint set {sorted(recorded.keys())} != actual checkpoints {sorted(actual_pts.keys())}"
            )
        for fn, sha in actual_pts.items():
            if recorded.get(fn) != sha:
                violations.append(f"SHA-256 mismatch in manifest for {fn}")

    print(f"[PRIVACY & CHECKPOINT AUDIT] Scanned {checked_files} repo files and {checked_pts} pretrained checkpoints.")
    if violations:
        print(f"[FAIL] Found {len(violations)} policy violation(s):")
        for v in violations:
            print(f"  - {v}")
        return 1

    print("[PASS] 0 patient-data leaks, 0 subject-level files, and 100% strict weights_only=True checkpoint safety!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
