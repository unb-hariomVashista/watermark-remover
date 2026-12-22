"""Lightweight, fast batch watermark removal library and CLI."""

from .detect import (
    build_gemini_star_shape,
    detect_batch_consensus,
    detect_gemini_watermark,
    detect_watermark_auto,
    dilate_mask,
    load_mask,
    mask_from_corner,
    mask_from_region,
)
from .inpaint import (
    inpaint_ai,
    inpaint_gemini,
    inpaint_harmonic_multiscale,
    inpaint_patch,
    is_ai_available,
    remove_alpha_watermark,
    remove_watermark,
)

__all__ = [
    "build_gemini_star_shape",
    "detect_batch_consensus",
    "detect_gemini_watermark",
    "detect_watermark_auto",
    "dilate_mask",
    "inpaint_ai",
    "inpaint_gemini",
    "inpaint_harmonic_multiscale",
    "inpaint_patch",
    "is_ai_available",
    "load_mask",
    "mask_from_corner",
    "mask_from_region",
    "remove_alpha_watermark",
    "remove_watermark",
]
