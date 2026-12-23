"""Unit and integration tests for deterministic inverse-alpha Gemini sparkle removal."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from scripts.calibrate import main as calibrate_main
from scripts.run_cli import main as cli_main
from src.api import app, get_assets_dir
from src.core import ALPHA_THRESHOLD, PRESET_ROI_SIZES, remove_sparkle, select_preset


def _make_sparkle_sprite(roi_size: int, icon_size: int, margin: int, peak_alpha: float = 0.42) -> tuple[np.ndarray, np.ndarray]:
    """Generate a realistic anti-aliased 4-pointed sparkle (alpha, BGR color) inside an ROI."""
    yy, xx = np.mgrid[0:roi_size, 0:roi_size].astype(np.float32)
    cy = roi_size - margin - icon_size / 2.0
    cx = roi_size - margin - icon_size / 2.0
    radius = icon_size / 2.0

    dist = (np.abs(xx - cx) / radius) ** 0.68 + (np.abs(yy - cy) / radius) ** 0.68
    alpha = np.clip((1.0 - dist) * (radius / 1.5) + 0.5, 0.0, 1.0) * peak_alpha
    alpha = np.where(alpha < ALPHA_THRESHOLD, 0.0, alpha).astype(np.float32)

    # Slight RGB tint gradient so multi-channel color recovery is tested as well.
    color = np.zeros((roi_size, roi_size, 3), dtype=np.float32)
    color[:, :, 0] = 255.0
    color[:, :, 1] = 248.0
    color[:, :, 2] = 240.0
    return alpha, color


def _apply_sparkle(
    clean_bgr: np.ndarray,
    alpha: np.ndarray,
    color: np.ndarray,
    dy: int = 0,
    dx: int = 0,
) -> np.ndarray:
    """Blend ``(alpha, color)`` onto the bottom-right ROI (optionally shifted by ``(dy, dx)``)."""
    out = clean_bgr.copy()
    h, w = out.shape[:2]
    r = alpha.shape[0]
    y0 = h - r + dy
    x0 = w - r + dx
    roi = out[y0 : y0 + r, x0 : x0 + r, :3].astype(np.float32)
    blended = alpha[..., None] * color + (1.0 - alpha[..., None]) * roi
    out[y0 : y0 + r, x0 : x0 + r, :3] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
    return out


def _psnr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    mse = float(np.mean((img_a.astype(np.float64) - img_b.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def test_select_preset_boundaries() -> None:
    assert select_preset(1024, 1024) == "small"
    assert select_preset(1920, 1024) == "small"
    assert select_preset(1024, 1920) == "small"
    assert select_preset(1025, 1025) == "large"
    assert select_preset(2048, 1536) == "large"
    assert select_preset(2048, 1536, preset="small") == "small"
    assert select_preset(640, 480, preset="large") == "large"


@pytest.mark.parametrize(
    ("preset", "img_shape", "icon_size", "margin"),
    [
        ("small", (480, 640), 48, 32),
        ("large", (1200, 1400), 96, 64),
    ],
)
def test_calibration_and_exact_pixel_recovery_psnr_above_50db(
    preset: str,
    img_shape: tuple[int, int],
    icon_size: int,
    margin: int,
) -> None:
    h, w = img_shape
    roi_size = PRESET_ROI_SIZES[preset]  # type: ignore[index]
    alpha_gt, color_gt = _make_sparkle_sprite(roi_size, icon_size, margin)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        assets_dir = tmp_dir / "assets"

        black = np.zeros((h, w, 3), dtype=np.uint8)
        white = np.full((h, w, 3), 255, dtype=np.uint8)
        black_wm = _apply_sparkle(black, alpha_gt, color_gt)
        white_wm = _apply_sparkle(white, alpha_gt, color_gt)

        black_path = tmp_dir / "black.png"
        white_path = tmp_dir / "white.png"
        cv2.imwrite(str(black_path), black_wm)
        cv2.imwrite(str(white_path), white_wm)

        rc = calibrate_main(
            [
                "--black", str(black_path),
                "--white", str(white_path),
                "--preset", preset,
                "--assets-dir", str(assets_dir),
            ]
        )
        assert rc == 0

        alpha_cal = np.load(assets_dir / f"{preset}_alpha.npy")
        color_cal = np.load(assets_dir / f"{preset}_color.npy")
        assert alpha_cal.shape == (roi_size, roi_size)
        assert color_cal.shape == (roi_size, roi_size, 3)
        assert float(np.max(np.abs(alpha_cal - alpha_gt))) < 0.01

        # Create a textured synthetic image so recovery is tested over real patterns/gradients.
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        clean = np.stack(
            [
                np.clip(110.0 + 70.0 * np.sin(xx * 0.09) + 30.0 * np.cos(yy * 0.07), 0, 255),
                np.clip(90.0 + 60.0 * np.cos(xx * 0.05 + yy * 0.04), 0, 255),
                np.clip(140.0 + 50.0 * np.sin(yy * 0.11), 0, 255),
            ],
            axis=2,
        ).astype(np.uint8)

        watermarked = _apply_sparkle(clean, alpha_gt, color_gt)
        recovered = remove_sparkle(watermarked, assets_dir=assets_dir, align_search=3, dering=False)

        full_psnr = _psnr(clean, recovered)
        roi_psnr = _psnr(
            clean[h - roi_size : h, w - roi_size : w],
            recovered[h - roi_size : h, w - roi_size : w],
        )
        assert full_psnr > 50.0
        assert roi_psnr > 50.0

        # Verify zero modification strictly outside the bottom-right ROI.
        outside_mask = np.ones((h, w), dtype=bool)
        outside_mask[h - roi_size : h, w - roi_size : w] = False
        assert np.array_equal(recovered[outside_mask], clean[outside_mask])


def test_shift_alignment_search_recovers_offset_sparkle() -> None:
    h, w = 320, 400
    roi_size = PRESET_ROI_SIZES["small"]
    alpha_gt, color_gt = _make_sparkle_sprite(roi_size, icon_size=48, margin=32)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        assets_dir = tmp_dir / "assets"
        assets_dir.mkdir()
        np.save(assets_dir / "small_alpha.npy", alpha_gt)
        np.save(assets_dir / "small_color.npy", color_gt)

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        clean = np.stack(
            [
                np.clip(120 + 60 * np.sin(xx * 0.08), 0, 255),
                np.clip(100 + 50 * np.cos(yy * 0.06), 0, 255),
                np.clip(130 + 40 * np.sin((xx + yy) * 0.05), 0, 255),
            ],
            axis=2,
        ).astype(np.uint8)

        # Shift sparkle by (-2, -2) inside the image to simulate minor crop/padding shift.
        shifted_wm = _apply_sparkle(clean, alpha_gt, color_gt, dy=-2, dx=-2)
        recovered = remove_sparkle(shifted_wm, assets_dir=assets_dir, align_search=3, dering=False)
        assert _psnr(clean, recovered) > 50.0


def test_bgra_preservation_and_jpeg_dering() -> None:
    h, w = 240, 240
    roi_size = PRESET_ROI_SIZES["small"]
    alpha_gt, color_gt = _make_sparkle_sprite(roi_size, icon_size=48, margin=32)

    with tempfile.TemporaryDirectory() as tmp:
        assets_dir = Path(tmp) / "assets"
        assets_dir.mkdir()
        np.save(assets_dir / "small_alpha.npy", alpha_gt)
        np.save(assets_dir / "small_color.npy", color_gt)

        clean = np.full((h, w, 4), 140, dtype=np.uint8)
        clean[:, :, 3] = 215
        wm = _apply_sparkle(clean, alpha_gt, color_gt)

        recovered = remove_sparkle(wm, assets_dir=assets_dir, dering=True)
        assert recovered.shape == (h, w, 4)
        assert np.array_equal(recovered[:, :, 3], clean[:, :, 3])
        assert _psnr(clean[:, :, :3], recovered[:, :, :3]) > 50.0


def test_cli_and_fastapi_clean_endpoint() -> None:
    h, w = 240, 320
    roi_size = PRESET_ROI_SIZES["small"]
    alpha_gt, color_gt = _make_sparkle_sprite(roi_size, icon_size=48, margin=32)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        assets_dir = tmp_dir / "assets"
        assets_dir.mkdir()
        np.save(assets_dir / "small_alpha.npy", alpha_gt)
        np.save(assets_dir / "small_color.npy", color_gt)

        clean = np.full((h, w, 3), 128, dtype=np.uint8)
        wm = _apply_sparkle(clean, alpha_gt, color_gt)

        in_dir = tmp_dir / "in"
        out_dir = tmp_dir / "out"
        in_dir.mkdir()
        in_path = in_dir / "gemini.png"
        cv2.imwrite(str(in_path), wm)

        # CLI batch test
        rc = cli_main(
            [
                "--input", str(in_dir),
                "--output", str(out_dir),
                "--assets-dir", str(assets_dir),
            ]
        )
        assert rc == 0
        out_file = out_dir / "gemini.png"
        assert out_file.is_file()
        cli_img = cv2.imread(str(out_file), cv2.IMREAD_COLOR)
        assert cli_img is not None
        assert _psnr(clean, cli_img) > 50.0

        # FastAPI /clean test
        app.dependency_overrides[get_assets_dir] = lambda: assets_dir
        try:
            client = TestClient(app)
            ok, buf = cv2.imencode(".png", wm)
            assert ok
            resp = client.post(
                "/clean",
                files={"file": ("gemini.png", buf.tobytes(), "image/png")},
            )
            assert resp.status_code == 200
            assert resp.headers["content-type"] == "image/png"
            decoded = cv2.imdecode(np.frombuffer(resp.content, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert decoded is not None
            assert decoded.shape == (h, w, 3)
            assert _psnr(clean, decoded) > 50.0
        finally:
            app.dependency_overrides.clear()


def test_proportional_fallback_from_large_to_small_resolution() -> None:
    ref_h, ref_w = 1500, 2000
    roi_size = 300
    alpha_large, color_large = _make_sparkle_sprite(roi_size, icon_size=96, margin=120)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        assets_dir = tmp_dir / "assets"

        black = np.zeros((ref_h, ref_w, 3), dtype=np.uint8)
        white = np.full((ref_h, ref_w, 3), 255, dtype=np.uint8)
        black_path = tmp_dir / "b.png"
        white_path = tmp_dir / "w.png"
        cv2.imwrite(str(black_path), _apply_sparkle(black, alpha_large, color_large))
        cv2.imwrite(str(white_path), _apply_sparkle(white, alpha_large, color_large))

        assert (
            calibrate_main(
                [
                    "--black", str(black_path),
                    "--white", str(white_path),
                    "--preset", "large",
                    "--roi-size", str(roi_size),
                    "--assets-dir", str(assets_dir),
                ]
            )
            == 0
        )

        # Target image is 0.6x smaller (width > 1024, height <= 1024 -> triggers 'small' + fallback to 'large').
        scale = 0.6
        th, tw = int(ref_h * scale), int(ref_w * scale)
        small_roi = int(round(roi_size * scale))
        alpha_s = cv2.resize(alpha_large, (small_roi, small_roi), interpolation=cv2.INTER_AREA)
        color_s = cv2.resize(color_large, (small_roi, small_roi), interpolation=cv2.INTER_LINEAR)

        clean_small = np.full((th, tw, 3), 160, dtype=np.uint8)
        wm_small = _apply_sparkle(clean_small, alpha_s, color_s)
        recovered = remove_sparkle(wm_small, assets_dir=assets_dir, dering=False)
        assert _psnr(clean_small, recovered) > 45.0


@pytest.mark.parametrize(
    ("img_w", "img_h", "s_size", "margin"),
    [
        (1408, 768, 46, 32),
        (2816, 1536, 96, 192),
    ],
)
def test_tier_lookup_handles_standard_and_inset_variants(
    img_w: int,
    img_h: int,
    s_size: int,
    margin: int,
) -> None:
    # Calibrate on standard (96, 64) layout, then test removal on (46, 32) and (96, 192) tiers.
    ref_h, ref_w, ref_roi = 1200, 1200, 160
    alpha_cal, color_cal = _make_sparkle_sprite(ref_roi, icon_size=96, margin=64)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        assets_dir = tmp_dir / "assets"
        b_path = tmp_dir / "b.png"
        w_path = tmp_dir / "w.png"
        cv2.imwrite(str(b_path), _apply_sparkle(np.zeros((ref_h, ref_w, 3), dtype=np.uint8), alpha_cal, color_cal))
        cv2.imwrite(str(w_path), _apply_sparkle(np.full((ref_h, ref_w, 3), 255, dtype=np.uint8), alpha_cal, color_cal))
        assert (
            calibrate_main(
                [
                    "--black", str(b_path),
                    "--white", str(w_path),
                    "--preset", "large",
                    "--roi-size", str(ref_roi),
                    "--assets-dir", str(assets_dir),
                ]
            )
            == 0
        )

        # Build exact target sprite placed at (W - M - S, H - M - S)
        yy, xx = np.mgrid[0:s_size, 0:s_size].astype(np.float32)
        c = s_size / 2.0
        r = s_size / 2.0
        dist = (np.abs(xx - c) / r) ** 0.68 + (np.abs(yy - c) / r) ** 0.68
        s_alpha = np.clip((1.0 - dist) * (r / 1.5) + 0.5, 0.0, 1.0) * 0.42
        s_alpha = np.where(s_alpha < ALPHA_THRESHOLD, 0.0, s_alpha).astype(np.float32)
        s_color = np.empty((s_size, s_size, 3), dtype=np.float32)
        s_color[:, :] = (255.0, 248.0, 240.0)

        clean = np.full((img_h, img_w, 3), 110, dtype=np.uint8)
        wm = clean.copy()
        y0, x0 = img_h - margin - s_size, img_w - margin - s_size
        wm[y0 : y0 + s_size, x0 : x0 + s_size] = np.clip(
            np.rint(s_alpha[..., None] * s_color + (1.0 - s_alpha[..., None]) * wm[y0 : y0 + s_size, x0 : x0 + s_size]),
            0,
            255,
        ).astype(np.uint8)

        recovered = remove_sparkle(wm, assets_dir=assets_dir, dering=False)
        assert _psnr(clean, recovered) > 45.0
