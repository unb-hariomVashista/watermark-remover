"""Watermark mask loading, region generation, and automatic detection."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageFilter

from .inpaint import _binary_dilate_step, _binary_erode_step


def dilate_mask(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    """Expand boolean mask outward by ``radius`` pixels."""
    if radius <= 0:
        return mask
    out = mask.copy()
    for _ in range(radius):
        out = _binary_dilate_step(out)
    return out


def load_mask(mask_path: str | Path, target_size: tuple[int, int]) -> np.ndarray:
    """Load a mask image and resize to ``target_size`` (width, height).

    Non-zero / bright pixels (> 127) become True. If the image has an alpha channel
    and is mostly transparent, the alpha channel is used.
    """
    with Image.open(mask_path) as im:
        if im.mode == "RGBA":
            alpha = np.asarray(im.getchannel("A"))
            # Use alpha if it varies meaningfully; otherwise convert to luminance
            if alpha.min() < 250 and alpha.max() > 10:
                mask_im = im.getchannel("A")
            else:
                mask_im = im.convert("L")
        else:
            mask_im = im.convert("L")

        if mask_im.size != target_size:
            mask_im = mask_im.resize(target_size, Image.Resampling.NEAREST)
        arr = np.asarray(mask_im, dtype=np.uint8)
        return arr > 127


def _parse_dim(token: str, full: int) -> int:
    token = token.strip()
    if token.endswith("%"):
        pct = float(token[:-1])
        return int(round(full * (pct / 100.0)))
    return int(round(float(token)))


def mask_from_region(size: tuple[int, int], region_str: str) -> np.ndarray:
    """Create a boolean mask from ``x,y,w,h`` (pixels or percentages like ``80%,85%,18%,12%``)."""
    w_img, h_img = size
    parts = [p.strip() for p in region_str.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Region must be 'x,y,w,h', got {region_str!r}")

    x = _parse_dim(parts[0], w_img)
    y = _parse_dim(parts[1], h_img)
    rw = _parse_dim(parts[2], w_img)
    rh = _parse_dim(parts[3], h_img)

    x0 = max(0, min(w_img, x))
    y0 = max(0, min(h_img, y))
    x1 = max(x0, min(w_img, x + rw))
    y1 = max(y0, min(h_img, y + rh))

    mask = np.zeros((h_img, w_img), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def mask_from_corner(
    size: tuple[int, int],
    corner: str,
    box_size: str = "20%x12%",
    margin: str = "2%",
) -> np.ndarray:
    """Create a rectangular mask anchored to a named corner or center."""
    w_img, h_img = size
    if "x" not in box_size.lower():
        raise ValueError(f"Corner size must be 'WxH' (e.g. '200x60' or '20%x12%'), got {box_size!r}")
    bw_str, bh_str = box_size.lower().split("x", 1)
    bw = _parse_dim(bw_str, w_img)
    bh = _parse_dim(bh_str, h_img)
    mx = _parse_dim(margin, w_img)
    my = _parse_dim(margin, h_img)

    c = corner.lower().strip()
    if c == "top-left":
        x0, y0 = mx, my
    elif c == "top-right":
        x0, y0 = w_img - bw - mx, my
    elif c == "bottom-left":
        x0, y0 = mx, h_img - bh - my
    elif c == "bottom-right":
        x0, y0 = w_img - bw - mx, h_img - bh - my
    elif c == "center":
        x0, y0 = (w_img - bw) // 2, (h_img - bh) // 2
    else:
        raise ValueError(
            f"Unknown corner {corner!r}. Expected top-left, top-right, bottom-left, bottom-right, or center."
        )

    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(w_img, x0 + bw)
    y1 = min(h_img, y0 + bh)

    mask = np.zeros((h_img, w_img), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def build_gemini_star_shape(
    yy: np.ndarray,
    xx: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    power: float = 0.68,
    feather: float = 1.0,
) -> np.ndarray:
    """Render an anti-aliased 4-pointed astroid sparkle shape in [0, 1]."""
    dx = np.abs(xx - cx) / radius
    dy = np.abs(yy - cy) / radius
    dist = (dx ** power) + (dy ** power)
    scale = max(2.0, radius / (1.5 * feather))
    return np.clip((1.0 - dist) * scale + 0.5, 0.0, 1.0).astype(np.float32)


def detect_gemini_watermark(
    image: np.ndarray,
    min_score: float = 0.18,
) -> tuple[int, int, int, float] | None:
    """Detect a Gemini 4-pointed sparkle watermark in the bottom-right corner.

    Uses 4-quadrant normalized gradient correlation along the bottom-right
    diagonal so repeating stripes or textures do not trigger false positives.

    Returns:
        ``(cx, cy, radius, score)`` if detected above ``min_score``, else ``None``.
    """
    h, w = image.shape[:2]
    if h < 128 or w < 128:
        return None

    y0, x0 = int(h * 0.76), int(w * 0.76)
    crop = image[y0:h, x0:w, :3].astype(np.float32)
    lum = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
    ch, cw = lum.shape

    gy = np.zeros_like(lum)
    gx = np.zeros_like(lum)
    gy[:-1, :] = lum[1:, :] - lum[:-1, :]
    gx[:, :-1] = lum[:, 1:] - lum[:, :-1]
    g2 = gx * gx + gy * gy

    best = (-1e9, 0, 0, 0)
    radii = sorted({max(14, int(round(w * f))) for f in (0.022, 0.024, 0.028, 0.035)})
    for r in radii:
        sz = 2 * r + 9
        if sz >= ch or sz >= cw:
            continue
        c = r + 4
        yy, xx = np.mgrid[0:sz, 0:sz]
        s = build_gemini_star_shape(yy, xx, float(c), float(c), float(r), power=0.68)
        sy, sx = np.gradient(s)
        fh, fw = ch + sz, cw + sz
        f_gx = np.fft.rfft2(gx, s=(fh, fw))
        f_gy = np.fft.rfft2(gy, s=(fh, fw))
        f_g2 = np.fft.rfft2(g2, s=(fh, fw))

        q_masks = (
            (yy < c) & (xx < c),
            (yy < c) & (xx >= c),
            (yy >= c) & (xx < c),
            (yy >= c) & (xx >= c),
        )
        q_nccs = []
        for qm in q_masks:
            qsx = sx * qm
            qsy = sy * qm
            qrw = ((np.hypot(qsx, qsy) > 0.05) & qm).astype(np.float32)
            dot = (
                np.fft.irfft2(f_gx * np.fft.rfft2(qsx[::-1, ::-1], s=(fh, fw)), s=(fh, fw))[
                    sz - 1 : ch, sz - 1 : cw
                ]
                + np.fft.irfft2(f_gy * np.fft.rfft2(qsy[::-1, ::-1], s=(fh, fw)), s=(fh, fw))[
                    sz - 1 : ch, sz - 1 : cw
                ]
            )
            loc_g2 = np.maximum(
                np.fft.irfft2(f_g2 * np.fft.rfft2(qrw[::-1, ::-1], s=(fh, fw)), s=(fh, fw))[
                    sz - 1 : ch, sz - 1 : cw
                ],
                1200.0,
            )
            qnorm = float(np.sqrt(np.sum(qsx * qsx + qsy * qsy))) + 1e-6
            q_nccs.append(dot / (qnorm * np.sqrt(loc_g2)))

        q_sorted = np.sort(np.stack(q_nccs, axis=0), axis=0)
        score_map = 0.4 * q_sorted[0] + 0.35 * q_sorted[1] + 0.25 * q_sorted[2]

        my, mx = np.mgrid[0 : score_map.shape[0], 0 : score_map.shape[1]]
        cys = y0 + my + sz // 2
        cxs = x0 + mx + sz // 2
        diag_ok = np.abs((w - cxs) - (h - cys)) <= max(16, int(0.025 * min(w, h)))
        margin_ok = ((w - cxs) >= r + 10) & ((h - cys) >= r + 10)
        score_map = np.where(diag_ok & margin_ok, score_map, -1.0)

        iy, ix = np.unravel_index(np.argmax(score_map), score_map.shape)
        sc = float(score_map[iy, ix])
        cy = y0 + int(iy) + sz // 2
        cx = x0 + int(ix) + sz // 2
        if sc > best[0]:
            best = (sc, cx, cy, r)

    if best[0] < min_score:
        return None
    return int(best[1]), int(best[2]), int(best[3]), float(best[0])


def detect_watermark_auto(
    image: np.ndarray,
    search_mask: np.ndarray | None = None,
    sensitivity: float = 0.5,
) -> np.ndarray:
    """Heuristically detect bright/desaturated or high-contrast overlay watermarks on a single image.

    Args:
        image: HxWxC uint8 array.
        search_mask: Optional boolean mask restricting where to search.
        sensitivity: Float in [0.0, 1.0]; higher detects fainter watermarks.
    """
    rgb = image[:, :, :3].astype(np.float32)
    # Luminance (Rec. 601)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # Estimate local smooth background using Gaussian blur
    lum_pil = Image.fromarray(np.clip(lum, 0, 255).astype(np.uint8), mode="L")
    bg_lum = np.asarray(lum_pil.filter(ImageFilter.GaussianBlur(radius=11)), dtype=np.float32)

    # High-pass positive and negative residuals
    diff = lum - bg_lum
    abs_diff = np.abs(diff)

    # Color saturation (low saturation often indicates white/gray text/logo watermarks)
    max_c = rgb.max(axis=2)
    min_c = rgb.min(axis=2)
    sat = (max_c - min_c) / np.maximum(max_c, 1.0)

    sens = float(np.clip(sensitivity, 0.0, 1.0))
    thresh_bright = 28.0 - 16.0 * sens
    thresh_edge = 38.0 - 18.0 * sens

    # Candidate 1: noticeably brighter than local background and relatively desaturated
    cand_bright = (diff > thresh_bright) & (sat < 0.35) & (lum > 110.0)
    # Candidate 2: strong sharp local anomaly (opaque text/logo)
    cand_sharp = abs_diff > thresh_edge

    mask = cand_bright | cand_sharp
    if search_mask is not None:
        mask &= search_mask

    # Morphological opening (erode then dilate) to remove single-pixel noise, then dilate slightly
    cleaned = _binary_dilate_step(_binary_erode_step(mask))
    if not np.any(cleaned):
        # Fallback if opening removed thin 1px strokes
        cleaned = mask
    return dilate_mask(cleaned, radius=1)


def detect_batch_consensus(
    image_paths: Iterable[Path],
    target_size: tuple[int, int] | None = None,
    sensitivity: float = 0.5,
    max_samples: int = 20,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Detect a static watermark shared across multiple images in a batch.

    Computes high-pass edge/residual consistency across images: random scene content
    cancels out while a fixed watermark remains consistent across samples.

    Returns:
        (mask, (width, height))
    """
    paths = list(image_paths)[:max_samples]
    if len(paths) < 2:
        raise ValueError("Batch consensus detection requires at least 2 images.")

    with Image.open(paths[0]) as first:
        base_size = target_size or first.size

    residuals: list[np.ndarray] = []
    lums: list[np.ndarray] = []
    for p in paths:
        with Image.open(p) as im:
            rgb_im = im.convert("RGB")
            if rgb_im.size != base_size:
                rgb_im = rgb_im.resize(base_size, Image.Resampling.BILINEAR)
            arr = np.asarray(rgb_im, dtype=np.float32)
            lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            bg = np.asarray(
                Image.fromarray(lum.astype(np.uint8), mode="L").filter(
                    ImageFilter.GaussianBlur(radius=9)
                ),
                dtype=np.float32,
            )
            residuals.append(lum - bg)
            lums.append(lum)

    stack_res = np.stack(residuals, axis=0)  # (N, H, W)
    mean_res = np.mean(stack_res, axis=0)
    std_res = np.std(stack_res, axis=0)

    # Consistent watermark has large |mean_res| relative to std_res across images
    sens = float(np.clip(sensitivity, 0.0, 1.0))
    consistency = np.abs(mean_res) / (std_res + 6.0)
    thresh_cons = 0.85 - 0.45 * sens
    thresh_mag = 10.0 - 5.0 * sens

    mask = (consistency > thresh_cons) & (np.abs(mean_res) > thresh_mag)
    # Remove isolated 1px speckles, then dilate to cover anti-aliased edges
    cleaned = _binary_dilate_step(_binary_erode_step(mask))
    if not np.any(cleaned):
        cleaned = mask
    return dilate_mask(cleaned, radius=2), base_size
