"""Unit and integration tests for watermark_remover."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from watermark_remover.cli import main as cli_main
from watermark_remover.detect import (
    build_gemini_star_shape,
    detect_batch_consensus,
    detect_gemini_watermark,
    detect_watermark_auto,
    mask_from_corner,
    mask_from_region,
)
from watermark_remover.inpaint import (
    inpaint_ai,
    inpaint_gemini,
    inpaint_harmonic_multiscale,
    inpaint_patch,
    remove_alpha_watermark,
    remove_watermark,
)


def _make_gradient_image(w: int = 160, h: int = 120) -> np.ndarray:
    x = np.linspace(40, 200, w, dtype=np.float32)[None, :]
    y = np.linspace(30, 180, h, dtype=np.float32)[:, None]
    r = np.broadcast_to(x, (h, w))
    g = np.broadcast_to(y, (h, w))
    b = np.broadcast_to(0.5 * (x + y), (h, w))
    return np.stack([r, g, b], axis=2).astype(np.uint8)


class TestWatermarkRemover(unittest.TestCase):
    def test_harmonic_inpaint_recovers_gradient(self) -> None:
        clean = _make_gradient_image(160, 120)
        watermarked = clean.copy()
        mask = np.zeros((120, 160), dtype=bool)
        mask[45:65, 60:110] = True
        watermarked[mask] = [255, 255, 255]

        result = inpaint_harmonic_multiscale(watermarked, mask, iterations=40, grain_strength=0.0)
        # Unmasked pixels outside 1px feathering should remain intact
        self.assertTrue(np.array_equal(result[:40, :50], clean[:40, :50]))

        err_before = np.abs(watermarked[mask].astype(float) - clean[mask].astype(float)).mean()
        err_after = np.abs(result[mask].astype(float) - clean[mask].astype(float)).mean()
        self.assertLess(err_after, 6.0)
        self.assertLess(err_after, err_before * 0.1)

    def test_patch_inpaint_textured_background(self) -> None:
        rng = np.random.default_rng(7)
        h, w = 100, 120
        yy, xx = np.mgrid[0:h, 0:w]
        base = (128 + 40 * np.sin(xx * 0.35) + rng.normal(0, 3, (h, w))).clip(0, 255)
        clean = np.stack([base, base * 0.9, base * 0.8], axis=2).astype(np.uint8)

        watermarked = clean.copy()
        mask = np.zeros((h, w), dtype=bool)
        mask[40:55, 50:70] = True
        watermarked[mask] = [250, 20, 20]

        result = inpaint_patch(watermarked, mask, patch_size=7, search_radius=20)
        err_before = np.abs(watermarked[mask].astype(float) - clean[mask].astype(float)).mean()
        err_after = np.abs(result[mask].astype(float) - clean[mask].astype(float)).mean()
        self.assertLess(err_after, err_before * 0.35)

    def test_alpha_watermark_removal(self) -> None:
        clean = _make_gradient_image(140, 100)
        mask = np.zeros((100, 140), dtype=bool)
        mask[35:55, 45:95] = True

        alpha = 0.4
        watermarked = clean.astype(np.float32)
        watermarked[mask] = (1.0 - alpha) * watermarked[mask] + alpha * 255.0
        watermarked_u8 = watermarked.clip(0, 255).astype(np.uint8)

        result = remove_alpha_watermark(watermarked_u8, mask)
        err_before = np.abs(watermarked_u8[mask].astype(float) - clean[mask].astype(float)).mean()
        err_after = np.abs(result[mask].astype(float) - clean[mask].astype(float)).mean()
        self.assertLess(err_after, 10.0)
        self.assertLess(err_after, err_before * 0.25)

    def test_region_and_corner_masks(self) -> None:
        m1 = mask_from_region((200, 100), "50%,50%,25%,20%")
        self.assertEqual(m1.shape, (100, 200))
        self.assertTrue(m1[55, 110])
        self.assertFalse(m1[10, 10])

        m2 = mask_from_corner((200, 100), "bottom-right", "40x20", "5")
        self.assertTrue(m2[85, 175])
        self.assertFalse(m2[10, 10])

    def test_auto_detect_single_image(self) -> None:
        clean = _make_gradient_image(160, 120)
        im = Image.fromarray(clean)
        draw = ImageDraw.Draw(im)
        draw.rectangle([100, 90, 145, 108], fill=(250, 250, 250))
        arr = np.asarray(im, dtype=np.uint8)

        search = mask_from_corner((160, 120), "bottom-right", "50%x35%", "0")
        detected = detect_watermark_auto(arr, search_mask=search, sensitivity=0.5)
        self.assertTrue(detected[95:105, 110:140].mean() > 0.7)
        self.assertFalse(np.any(detected[:50, :50]))

    def test_batch_consensus_detection_and_cli(self) -> None:
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "in"
            out_dir = Path(tmp) / "out"
            masks_dir = Path(tmp) / "masks"
            in_dir.mkdir()

            for i in range(5):
                # Different random smooth background per image
                bg = rng.integers(30, 150, size=(12, 16, 3), dtype=np.uint8)
                im = Image.fromarray(bg).resize((160, 120), Image.Resampling.BILINEAR)
                draw = ImageDraw.Draw(im)
                # Static white watermark bar in bottom-right
                draw.rectangle([105, 92, 148, 108], fill=(245, 245, 245))
                im.save(in_dir / f"sample_{i}.png")

            mask, size = detect_batch_consensus(sorted(in_dir.glob("*.png")), sensitivity=0.5)
            self.assertEqual(size, (160, 120))
            self.assertGreater(mask[95:105, 110:144].mean(), 0.7)

            rc = cli_main(
                [
                    str(in_dir),
                    "-o",
                    str(out_dir),
                    "--auto-batch",
                    "--mode",
                    "harmonic",
                    "--save-masks",
                    str(masks_dir),
                    "--quiet",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(list(out_dir.glob("*.png"))), 5)
            self.assertEqual(len(list(masks_dir.glob("*_mask.png"))), 5)

    def test_cli_default_bottom_right_no_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "photo.png"
            out_path = Path(tmp) / "photo_clean.png"
            clean = _make_gradient_image(160, 120)
            im = Image.fromarray(clean)
            draw = ImageDraw.Draw(im)
            draw.rectangle([132, 102, 152, 114], fill=(250, 250, 250))
            im.save(img_path)

            rc = cli_main([str(img_path), "-o", str(out_path), "--quiet"])
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.exists())

    def test_ai_inpaint_crop_and_auto_fallback(self) -> None:
        clean = _make_gradient_image(160, 120)
        mask = np.zeros((120, 160), dtype=bool)
        mask[50:70, 60:90] = True
        watermarked = clean.copy()
        watermarked[mask] = [255, 255, 255]

        # Mock LaMa model returning the clean crop
        def fake_lama(pil_img, pil_mask):
            return Image.fromarray(clean[0 : pil_img.height, 0 : pil_img.width], mode="RGB")

        with patch("watermark_remover.inpaint._get_lama_model", return_value=fake_lama):
            res = inpaint_ai(watermarked, mask, pad=60)
            self.assertEqual(res.shape, watermarked.shape)
            # Outside mask stays untouched
            self.assertTrue(np.array_equal(res[:20, :20], watermarked[:20, :20]))

        with patch("watermark_remover.inpaint.is_ai_available", return_value=False):
            fallback = remove_watermark(watermarked, mask, mode="auto")
            self.assertEqual(fallback.shape, watermarked.shape)

    def test_gemini_star_detection_and_reverse_alpha(self) -> None:
        h, w = 256, 256
        yy, xx = np.mgrid[0:h, 0:w]
        stripes = (120 + 60 * np.sin((xx + yy) * 0.25)).astype(np.float32)
        clean = np.stack([stripes, stripes * 0.95, stripes * 0.9], axis=2).clip(0, 255).astype(np.uint8)

        cx, cy, r = 224, 224, 16
        star = build_gemini_star_shape(yy, xx, float(cx), float(cy), float(r), power=0.68)
        alpha = 0.35
        watermarked = ((1.0 - alpha * star[:, :, None]) * clean.astype(np.float32) + alpha * star[:, :, None] * 255.0).clip(0, 255).astype(np.uint8)

        det = detect_gemini_watermark(watermarked)
        self.assertIsNotNone(det)
        dx, dy, dr, _ = det
        self.assertLessEqual(abs(dx - cx), 2)
        self.assertLessEqual(abs(dy - cy), 2)

        cleaned, found = inpaint_gemini(watermarked)
        self.assertTrue(found)
        inside = star > 0.5
        err_before = np.abs(watermarked[inside].astype(float) - clean[inside].astype(float)).mean()
        err_after = np.abs(cleaned[inside].astype(float) - clean[inside].astype(float)).mean()
        self.assertLess(err_after, 6.0)
        self.assertLess(err_after, err_before * 0.15)


if __name__ == "__main__":
    unittest.main()
