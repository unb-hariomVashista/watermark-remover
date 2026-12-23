"""Two-image calibration script extracting exact alpha and watermark color maps."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core import (  # noqa: E402
    ALPHA_THRESHOLD,
    DEFAULT_ASSETS_DIR,
    PRESET_ROI_SIZES,
    PresetName,
    clear_calibration_cache,
)


def _compute_roi_alpha_color(
    black_bgr: np.ndarray,
    white_bgr: np.ndarray,
    roi_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = black_bgr.shape[:2]
    black_roi = black_bgr[h - roi_size : h, w - roi_size : w, :3].astype(np.float32)
    white_roi = white_bgr[h - roi_size : h, w - roi_size : w, :3].astype(np.float32)

    alpha_raw = 1.0 - np.mean((white_roi - black_roi) / 255.0, axis=2)
    alpha = np.where(alpha_raw < ALPHA_THRESHOLD, 0.0, np.clip(alpha_raw, 0.0, 1.0)).astype(np.float32)

    color = np.divide(
        black_roi,
        alpha[..., None],
        out=np.zeros_like(black_roi, dtype=np.float32),
        where=alpha[..., None] > ALPHA_THRESHOLD,
    )
    color = np.clip(color, 0.0, 255.0).astype(np.float32)
    return alpha, color


def calibrate_from_arrays(
    black_bgr: np.ndarray,
    white_bgr: np.ndarray,
    preset: PresetName,
    roi_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute calibrated ``(alpha, color)`` arrays from solid black and white Gemini images."""
    if preset not in PRESET_ROI_SIZES:
        raise ValueError(f"Unsupported preset {preset!r}; expected one of {tuple(PRESET_ROI_SIZES)}.")
    if black_bgr.shape[:2] != white_bgr.shape[:2]:
        raise ValueError(
            f"Black and white image dimensions must match, got {black_bgr.shape[:2]} vs {white_bgr.shape[:2]}."
        )

    h, w = black_bgr.shape[:2]
    target_roi = roi_size if roi_size is not None else min(PRESET_ROI_SIZES[preset], h, w)
    if h < target_roi or w < target_roi:
        raise ValueError(
            f"Calibration images ({w}x{h}) must be at least {target_roi}x{target_roi} for preset {preset!r}."
        )

    alpha, color = _compute_roi_alpha_color(black_bgr, white_bgr, target_roi)

    # If the sparkle sits slightly farther from the corner, auto-scan the bottom-right quadrant.
    if roi_size is None and not np.any(alpha > ALPHA_THRESHOLD):
        scan_roi = min(h // 2, w // 2, 640)
        if scan_roi > target_roi:
            scan_alpha, _ = _compute_roi_alpha_color(black_bgr, white_bgr, scan_roi)
            ys, xs = np.where(scan_alpha > ALPHA_THRESHOLD)
            if ys.size > 0:
                needed = max(scan_roi - int(ys.min()), scan_roi - int(xs.min())) + 16
                target_roi = min(max(target_roi, needed), h, w)
                alpha, color = _compute_roi_alpha_color(black_bgr, white_bgr, target_roi)

    if not np.any(alpha > ALPHA_THRESHOLD):
        raise RuntimeError(
            "No watermark signal detected in the bottom-right region between black and white images. "
            "Verify both inputs are solid black/white Gemini outputs of identical resolution."
        )

    return alpha, color


def calibrate_files(
    black_path: str | Path,
    white_path: str | Path,
    preset: PresetName,
    assets_dir: str | Path = DEFAULT_ASSETS_DIR,
    roi_size: int | None = None,
) -> tuple[Path, Path]:
    """Load calibration images, compute alpha/color maps, and save ``.npy`` + metadata in ``assets_dir``."""
    black_img = cv2.imread(str(black_path), cv2.IMREAD_COLOR)
    if black_img is None:
        raise FileNotFoundError(f"Failed to read black calibration image: {black_path}")
    white_img = cv2.imread(str(white_path), cv2.IMREAD_COLOR)
    if white_img is None:
        raise FileNotFoundError(f"Failed to read white calibration image: {white_path}")

    alpha, color = calibrate_from_arrays(black_img, white_img, preset=preset, roi_size=roi_size)

    out_dir = Path(assets_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alpha_out = out_dir / f"{preset}_alpha.npy"
    color_out = out_dir / f"{preset}_color.npy"
    meta_out = out_dir / f"{preset}_meta.json"
    np.save(alpha_out, alpha)
    np.save(color_out, color)
    meta_out.write_text(
        json.dumps(
            {
                "ref_width": int(black_img.shape[1]),
                "ref_height": int(black_img.shape[0]),
                "roi_size": int(alpha.shape[0]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    clear_calibration_cache()
    return alpha_out, color_out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="calibrate-sparkle",
        description="Calibrate Gemini sparkle alpha and color maps from solid black/white outputs.",
    )
    parser.add_argument("--black", type=Path, required=True, help="Solid black Gemini image path.")
    parser.add_argument("--white", type=Path, required=True, help="Solid white Gemini image path.")
    parser.add_argument("--preset", type=str, required=True, choices=tuple(PRESET_ROI_SIZES))
    parser.add_argument("--roi-size", type=int, default=None, help="Optional explicit bottom-right ROI size.")
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    alpha_path, color_path = calibrate_files(
        black_path=args.black,
        white_path=args.white,
        preset=args.preset,
        assets_dir=args.assets_dir,
        roi_size=args.roi_size,
    )
    alpha = np.load(alpha_path)
    active_px = int((alpha > ALPHA_THRESHOLD).sum())
    print(
        f"Saved {alpha_path} and {color_path} "
        f"(roi={alpha.shape[0]}x{alpha.shape[1]}, active pixels={active_px}, max_alpha={alpha.max():.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
