# Copyright © 2026 Neywa Labs Inc.
# Adapted from inclusionAI/GroovaMusic (GroovaMusic Academic Research License).

"""Native MLX implementation of GroovaMusic Producer."""

from .config import DOWNLOAD_PATTERNS, MODEL_ID, ModelConfig, prepare_model_path
from .groovamusic import Model, load_runtime_weights

DETECTION_HINTS = {
    "model_type_aliases": {"groovamusic", "groova-music", "groova_music"},
    "architectures": {"GroovaModel"},
    "path_patterns": {"groovamusic", "groova-music", "groova_music"},
}

__all__ = [
    "DOWNLOAD_PATTERNS",
    "MODEL_ID",
    "Model",
    "ModelConfig",
    "load_runtime_weights",
    "prepare_model_path",
]
