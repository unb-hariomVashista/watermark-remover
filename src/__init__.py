"""Deterministic Gemini visible sparkle watermark remover."""

from .core import (
    ALPHA_THRESHOLD,
    DEFAULT_ASSETS_DIR,
    PRESET_ROI_SIZES,
    load_calibration,
    remove_sparkle,
    select_preset,
)

__all__ = [
    "ALPHA_THRESHOLD",
    "DEFAULT_ASSETS_DIR",
    "PRESET_ROI_SIZES",
    "load_calibration",
    "remove_sparkle",
    "select_preset",
]
