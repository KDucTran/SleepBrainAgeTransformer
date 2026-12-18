"""
Strict `weights_only=True` PyTorch checkpoint loader, multi-seed ensemble bundler,
and zero-patient-data security inspector.
"""

from pathlib import Path
from typing import Any, Dict, List

import torch

ALLOWED_TOP_KEYS = {
    "schema_version",
    "model_family",
    "variant_spec",
    "is_ensemble",
    "seeds",
    "seed",
    "model_state",
    "members",
    "base_age",
    "spec_mean",
    "spec_std",
    "val_bias_alpha",
    "val_bias_beta",
    "ens5_ref_bias_alpha",
    "ens5_ref_bias_beta",
    "max_epochs_night",
    "trainable_params",
    "best_val_mae",
    "privacy_statement",
}

ALLOWED_VARIANT_KEYS = {
    "key",
    "short_label",
    "display_name",
    "protocol",
    "use_stage",
    "use_events",
    "use_conv",
    "use_pos_enc",
    "num_layers",
    "pooling",
}

# Cohort cardinalities from SHHS / MESA / ABC that must NEVER appear as subject-level tensor lengths inside a checkpoint
FORBIDDEN_COHORT_LENGTHS = {
    30, 31, 39, 47, 49, 78, 122, 195, 214, 468, 481, 491, 492,
    759, 806, 1366, 2056, 2291, 2519, 2647, 2651, 2911, 2935,
    2995, 2999, 3011, 3274, 5793, 5797, 6058, 8444, 8736,
}

FORBIDDEN_SUBSTRINGS = (
    "nsrrid",
    "mesaid",
    "edf_path",
    "xml_path",
    "rec_00",
    "subj_00",
    "/volumes/",
    "shhs1-",
    "shhs2-",
    "mesa-sleep-",
)


def _clean_state_dict(state_dict: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    clean: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        t = torch.as_tensor(v, dtype=torch.float32).detach().cpu().clone()
        clean[str(k)] = t
    return clean


def sanitize_checkpoint_dict(
    raw_obj: Dict[str, Any],
    val_bias_alpha: float,
    val_bias_beta: float,
    ens5_ref_bias_alpha: float = None,
    ens5_ref_bias_beta: float = None,
    trainable_params: int = None,
) -> Dict[str, Any]:
    """Convert a training checkpoint into a strict `weights_only=True`-compatible dict
    containing ONLY pure PyTorch float32 tensors and primitive metadata (zero NumPy pickles, zero data)."""
    raw_spec = raw_obj.get("variant_spec") or raw_obj.get("variant_config") or {}
    vkey = str(raw_spec.get("key", raw_obj.get("variant_key", "primary_locked_trimodal")))
    variant_spec = {
        "key": vkey,
        "short_label": str(raw_spec.get("short_label", vkey)),
        "display_name": str(raw_spec.get("display_name", vkey)),
        "protocol": str(
            raw_spec.get("protocol", "primary_leading" if vkey == "primary_locked_trimodal" else "ablation_midpoint")
        ),
        "use_stage": bool(raw_spec.get("use_stage", True)),
        "use_events": bool(raw_spec.get("use_events", True)),
        "use_conv": bool(raw_spec.get("use_conv", True)),
        "use_pos_enc": bool(raw_spec.get("use_pos_enc", True)),
        "num_layers": int(raw_spec.get("num_layers", 3)),
        "pooling": str(raw_spec.get("pooling", "salience")),
    }

    spec_mean = torch.as_tensor(raw_obj["spec_mean"], dtype=torch.float32).detach().cpu().reshape(64).clone()
    spec_std = torch.as_tensor(raw_obj["spec_std"], dtype=torch.float32).detach().cpu().reshape(64).clone()
    base_age = float(raw_obj.get("base_age", 61.43343518114361))

    if "members" in raw_obj and isinstance(raw_obj["members"], list) and len(raw_obj["members"]) > 0:
        members = []
        seeds = []
        for m in raw_obj["members"]:
            sd = int(m["seed"])
            seeds.append(sd)
            members.append({
                "seed": sd,
                "model_state": _clean_state_dict(m["model_state"]),
                "best_val_mae": float(m.get("best_val_mae", float("nan"))),
            })
        is_ens = len(members) > 1
        primary_state = members[0]["model_state"]
        seed0 = seeds[0]
        best_val = float(sum(m["best_val_mae"] for m in members) / len(members))
    elif "all_seed_states" in raw_obj and isinstance(raw_obj["all_seed_states"], dict):
        members = []
        seeds = []
        for sd_k, st_d in sorted(raw_obj["all_seed_states"].items(), key=lambda x: int(x[0])):
            sd = int(sd_k)
            seeds.append(sd)
            members.append({"seed": sd, "model_state": _clean_state_dict(st_d), "best_val_mae": float("nan")})
        is_ens = len(members) > 1
        primary_state = members[0]["model_state"]
        seed0 = seeds[0]
        best_val = float(raw_obj.get("best_val_mae", float("nan")))
    else:
        seed0 = int(raw_obj.get("seed", 42))
        seeds = [seed0]
        primary_state = _clean_state_dict(raw_obj["model_state"])
        best_val = float(raw_obj.get("best_val_mae", float("nan")))
        members = [{"seed": seed0, "model_state": primary_state, "best_val_mae": best_val}]
        is_ens = False

    if trainable_params is None:
        trainable_params = int(
            sum(t.numel() for name, t in primary_state.items() if name not in {"base_age", "pos_enc"})
        )

    sanitized: Dict[str, Any] = {
        "schema_version": "2.0-weights-only",
        "model_family": "SleepBrainAgeTransformer",
        "variant_spec": variant_spec,
        "is_ensemble": bool(is_ens),
        "seeds": [int(s) for s in seeds],
        "seed": int(seed0),
        "model_state": primary_state,
        "members": members,
        "base_age": float(base_age),
        "spec_mean": spec_mean,
        "spec_std": spec_std,
        "val_bias_alpha": float(val_bias_alpha),
        "val_bias_beta": float(val_bias_beta),
        "ens5_ref_bias_alpha": float(ens5_ref_bias_alpha if ens5_ref_bias_alpha is not None else val_bias_alpha),
        "ens5_ref_bias_beta": float(ens5_ref_bias_beta if ens5_ref_bias_beta is not None else val_bias_beta),
        "max_epochs_night": int(raw_obj.get("max_epochs_night", 1200)),
        "trainable_params": int(trainable_params),
        "best_val_mae": float(best_val),
        "privacy_statement": (
            "Contains ONLY aggregate neural network parameters and 64-bin training spectral "
            "standardization moments. Zero subject-level data or NSRR identifiers."
        ),
    }
    return sanitized


def load_sanitized_checkpoint(ckpt_path: Path, map_location: str = "cpu") -> Dict[str, Any]:
    """Load a checkpoint strictly with `weights_only=True` so untrusted pickle execution is impossible."""
    p = Path(ckpt_path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    obj = torch.load(p, map_location=map_location, weights_only=True)
    if not isinstance(obj, dict) or "spec_mean" not in obj or ("model_state" not in obj and "members" not in obj):
        raise ValueError(f"Invalid SleepBrainAgeTransformer checkpoint structure in {p}")
    return obj


def inspect_checkpoint_security(ckpt_path: Path) -> List[str]:
    """Audit a `.pt` checkpoint file for:
      1) Strict `torch.load(..., weights_only=True)` compliance (no arbitrary Python/NumPy objects).
      2) Strict key whitelist compliance.
      3) Zero cohort-length subject vectors or participant identifier strings.
    Returns a list of violation strings (empty list == 100% PASS)."""
    violations: List[str] = []
    p = Path(ckpt_path)
    try:
        obj = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as exc:
        return [f"{p.name}: Failed strict weights_only=True load ({type(exc).__name__}: {exc})"]

    if not isinstance(obj, dict):
        return [f"{p.name}: Top-level checkpoint object is {type(obj).__name__}, expected dict"]

    extra_keys = set(obj.keys()) - ALLOWED_TOP_KEYS
    if extra_keys:
        violations.append(f"{p.name}: Unexpected top-level keys {sorted(extra_keys)}")

    vspec = obj.get("variant_spec", {})
    if not isinstance(vspec, dict) or (set(vspec.keys()) - ALLOWED_VARIANT_KEYS):
        violations.append(f"{p.name}: Invalid variant_spec keys {list(vspec.keys()) if isinstance(vspec, dict) else type(vspec)}")

    def _walk(node: Any, path_str: str) -> None:
        if isinstance(node, torch.Tensor):
            if not node.is_floating_point():
                violations.append(f"{p.name} [{path_str}]: Non-float tensor dtype {node.dtype}")
            for dim_len in node.shape:
                if int(dim_len) in FORBIDDEN_COHORT_LENGTHS:
                    violations.append(
                        f"{p.name} [{path_str}]: Suspicious subject-cardinality tensor shape {tuple(node.shape)}"
                    )
        elif isinstance(node, str):
            low = node.lower()
            for bad in FORBIDDEN_SUBSTRINGS:
                if bad in low:
                    violations.append(f"{p.name} [{path_str}]: Forbidden identifier substring '{bad}' in string")
        elif isinstance(node, dict):
            for k, v in node.items():
                _walk(k, f"{path_str}.<key>")
                _walk(v, f"{path_str}.{k}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _walk(item, f"{path_str}[{idx}]")
        elif not isinstance(node, (int, float, bool, type(None))):
            violations.append(f"{p.name} [{path_str}]: Disallowed value type {type(node).__name__}")

    _walk(obj, "root")

    for k_vec in ("spec_mean", "spec_std"):
        t = obj.get(k_vec)
        if not isinstance(t, torch.Tensor) or tuple(t.shape) != (64,):
            violations.append(f"{p.name}: '{k_vec}' must be a (64,) float32 torch.Tensor")

    return violations
