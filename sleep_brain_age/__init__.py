"""
SleepBrainAgeTransformer — Reusable single-channel sleep EEG (C4-M1) brain-age estimation
and Salience Gate Enrichment Ratio (SER) profiling package.

Contains zero patient data. Loads strictly weights_only=True PyTorch checkpoints.
"""

from .checkpoints import inspect_checkpoint_security, load_sanitized_checkpoint, sanitize_checkpoint_dict
from .models import (
    ConfigurableSleepBrainAgeTransformer,
    MAX_EPOCHS_NIGHT,
    ModelVariant,
    PrimarySleepBrainAgeTransformer,
    build_model_from_spec,
    count_trainable_params,
)
from .predictor import NightPredictionResult, SleepBrainAgePredictor
from .signal_io import (
    SPEC_FREQS,
    extract_welch_log_psd_and_tabular,
    inspect_edf_channels,
    load_annotations_flexible,
    load_custom_edf_c4m1,
)

__version__ = "1.0.0"
__all__ = [
    "MAX_EPOCHS_NIGHT",
    "SPEC_FREQS",
    "ModelVariant",
    "PrimarySleepBrainAgeTransformer",
    "ConfigurableSleepBrainAgeTransformer",
    "build_model_from_spec",
    "count_trainable_params",
    "load_sanitized_checkpoint",
    "sanitize_checkpoint_dict",
    "inspect_checkpoint_security",
    "inspect_edf_channels",
    "load_custom_edf_c4m1",
    "load_annotations_flexible",
    "extract_welch_log_psd_and_tabular",
    "NightPredictionResult",
    "SleepBrainAgePredictor",
]
