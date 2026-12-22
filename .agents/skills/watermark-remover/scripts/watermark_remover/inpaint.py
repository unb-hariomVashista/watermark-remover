"""Fast, lightweight watermark removal algorithms using NumPy and Pillow."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageFilter


def _mask_bbox(mask: np.ndarray, pad: int = 32) -> tuple[int, int, int, int] | None:
    """Return padded (y0, y1, x0, x1) bounding box of True pixels in mask."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    h, w = mask.shape
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    return y0, y1, x0, x1


def _binary_dilate_step(mask: np.ndarray) -> np.ndarray:
    """Dilate a 2D boolean mask by 1 pixel (8-connected)."""
    h, w = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            out |= padded[dy : dy + h, dx : dx + w]
    return out


def _binary_erode_step(mask: np.ndarray) -> np.ndarray:
    """Erode a 2D boolean mask by 1 pixel (4-connected)."""
    h, w = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        padded[1 : 1 + h, 1 : 1 + w]
        & padded[0:h, 1 : 1 + w]
        & padded[2 : 2 + h, 1 : 1 + w]
        & padded[1 : 1 + h, 0:w]
        & padded[1 : 1 + h, 2 : 2 + w]
    )


def _feather_mask(mask: np.ndarray, radius: float = 1.5) -> np.ndarray:
    """Return float32 alpha mask in [0, 1] with soft edges for seamless blending."""
    if radius <= 0:
        return mask.astype(np.float32)
    pil_m = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    blurred = pil_m.filter(ImageFilter.GaussianBlur(radius=radius))
    alpha = np.asarray(blurred, dtype=np.float32) / 255.0
    # Keep interior fully opaque where mask is True, feather outward slightly
    return np.maximum(mask.astype(np.float32), alpha)


def _diffuse_step(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """One 8-neighbor distance-weighted harmonic diffusion step on masked pixels."""
    h, w, c = img.shape
    # Pad by replicating edge pixels so borders stay valid
    p = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
    d = 0.70710678  # 1 / sqrt(2)
    accum = (
        p[0:h, 1 : 1 + w]
        + p[2 : 2 + h, 1 : 1 + w]
        + p[1 : 1 + h, 0:w]
        + p[1 : 1 + h, 2 : 2 + w]
        + d
        * (
            p[0:h, 0:w]
            + p[0:h, 2 : 2 + w]
            + p[2 : 2 + h, 0:w]
            + p[2 : 2 + h, 2 : 2 + w]
        )
    )
    norm = 4.0 + 4.0 * d
    updated = accum / norm
    out = img.copy()
    out[mask] = updated[mask]
    return out


def _harmonic_pyramid(img: np.ndarray, mask: np.ndarray, iterations: int) -> np.ndarray:
    """Recursive coarse-to-fine harmonic diffusion."""
    h, w, _ = img.shape
    if not np.any(mask):
        return img

    # Base case: small enough to diffuse directly
    if h <= 16 or w <= 16 or int(mask.sum()) <= 16:
        cur = img.copy()
        # Initialize masked pixels with mean of unmasked pixels
        if np.any(~mask):
            cur[mask] = img[~mask].mean(axis=0)
        for _ in range(max(iterations, 24)):
            cur = _diffuse_step(cur, mask)
        return cur

    # Mask-aware 2x downsampling so watermark pixels never bleed into coarser levels
    valid = (~mask).astype(np.float32)[:, :, None]
    clean_img = img * valid
    nh, nw = max(4, h // 2), max(4, w // 2)

    # Box-average 2x2 blocks where possible
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    blk_img = clean_img[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2, 3).sum(axis=(1, 3))
    blk_cnt = valid[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2, 1).sum(axis=(1, 3))
    small_mask = blk_cnt[:, :, 0] < 0.5
    fallback_col = img[~mask].mean(axis=0) if np.any(~mask) else np.zeros(3, dtype=np.float32)
    small_img = np.where(blk_cnt > 0, blk_img / np.maximum(blk_cnt, 1.0), fallback_col)
    if small_img.shape[:2] != (nh, nw):
        small_img = np.asarray(
            Image.fromarray(np.clip(small_img, 0, 255).astype(np.uint8)).resize(
                (nw, nh), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        small_mask = (
            np.asarray(
                Image.fromarray((small_mask.astype(np.uint8) * 255), mode="L").resize(
                    (nw, nh), Image.Resampling.NEAREST
                ),
                dtype=np.uint8,
            )
            > 127
        )

    coarse = _harmonic_pyramid(small_img, small_mask, max(12, iterations // 2))

    # Upsample coarse result to initialize masked pixels
    coarse_pil = Image.fromarray(np.clip(coarse, 0, 255).astype(np.uint8))
    upsampled = np.asarray(
        coarse_pil.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32
    )

    cur = img.copy()
    cur[mask] = upsampled[mask]

    # Refine at current resolution
    for _ in range(iterations):
        cur = _diffuse_step(cur, mask)
    return cur


def inpaint_harmonic_multiscale(
    image: np.ndarray,
    mask: np.ndarray,
    iterations: int = 35,
    grain_strength: float = 0.25,
) -> np.ndarray:
    """Fast multi-scale harmonic inpainting with subtle boundary grain matching.

    Args:
        image: RGB/RGBA uint8 array of shape (H, W, C).
        mask: Boolean array of shape (H, W) where True indicates watermark pixels.
        iterations: Diffusion iterations per pyramid level.
        grain_strength: Amount of local boundary noise/texture to add (0 to disable).

    Returns:
        Inpainted uint8 array of same shape as ``image``.
    """
    if not np.any(mask):
        return image.copy()

    bbox = _mask_bbox(mask, pad=32)
    if bbox is None:
        return image.copy()
    y0, y1, x0, x1 = bbox

    has_alpha = image.shape[2] == 4
    rgb = image[y0:y1, x0:x1, :3].astype(np.float32)
    sub_mask = mask[y0:y1, x0:x1]

    filled = _harmonic_pyramid(rgb, sub_mask, iterations=iterations)

    # Match subtle high-frequency texture/grain from the immediate boundary ring
    if grain_strength > 0 and np.any(~sub_mask):
        ring = _binary_dilate_step(_binary_dilate_step(sub_mask)) & (~sub_mask)
        if np.any(ring):
            ring_pixels = rgb[ring]
            # Estimate local high-frequency std from neighbor differences
            local_std = float(np.std(ring_pixels - ring_pixels.mean(axis=0), axis=0).mean())
            # Only add subtle grain when background isn't flat solid color
            if 1.5 < local_std < 35.0:
                rng = np.random.default_rng(42)
                noise = rng.normal(0.0, local_std * grain_strength * 0.35, size=filled.shape)
                filled = np.where(sub_mask[:, :, None], filled + noise, filled)

    # Soften boundary transition
    alpha = _feather_mask(sub_mask, radius=1.0)[:, :, None]
    blended = np.where(sub_mask[:, :, None], filled, rgb)
    # Only feather the 1px outside edge slightly
    outer_blend = alpha * filled + (1.0 - alpha) * rgb
    final_rgb = np.where(sub_mask[:, :, None], blended, outer_blend)

    out = image.copy()
    out[y0:y1, x0:x1, :3] = np.clip(final_rgb, 0, 255).astype(np.uint8)
    if has_alpha:
        out[y0:y1, x0:x1, 3] = image[y0:y1, x0:x1, 3]
    return out


def inpaint_patch(
    image: np.ndarray,
    mask: np.ndarray,
    patch_size: int = 7,
    search_radius: int = 36,
) -> np.ndarray:
    """Exemplar/patch-based texture synthesis for textured backgrounds.

    Uses Criminisi-style structure-guided priority filling and vectorized SSD
    patch matching so edges and stripes propagate cleanly across the mask.
    """
    if not np.any(mask):
        return image.copy()

    if patch_size % 2 == 0:
        patch_size += 1
    half = patch_size // 2

    bbox = _mask_bbox(mask, pad=search_radius + half + 4)
    if bbox is None:
        return image.copy()
    y0, y1, x0, x1 = bbox

    rgb = image[y0:y1, x0:x1, :3].astype(np.float32)
    cur_mask = mask[y0:y1, x0:x1].copy()

    # Pre-fill with harmonic diffusion as fallback for any edge cases
    work = _harmonic_pyramid(rgb, cur_mask, iterations=18)

    h, w, _ = work.shape
    # Pad working buffer and mask for clean patch extraction
    p_work = np.pad(work, ((half, half), (half, half), (0, 0)), mode="edge")
    p_known = np.pad(~cur_mask, ((half, half), (half, half)), mode="constant", constant_values=False)

    # Precompute all candidate source patches (patches where ALL pixels are originally known)
    orig_known = ~cur_mask
    if h >= patch_size and w >= patch_size:
        known_windows = sliding_window_view(orig_known, (patch_size, patch_size))
        valid_sources = np.all(known_windows, axis=(2, 3))
        src_ys, src_xs = np.where(valid_sources)
        # Shift to center coordinates in unpadded `work`
        src_cy = src_ys + half
        src_cx = src_xs + half
    else:
        src_cy = np.array([], dtype=np.int32)
        src_cx = np.array([], dtype=np.int32)

    if src_cy.size == 0:
        # No full valid source patches; fall back to harmonic result
        out = image.copy()
        out[y0:y1, x0:x1, :3] = np.clip(work, 0, 255).astype(np.uint8)
        return out

    # Limit source pool for speed if very large
    if src_cy.size > 2500:
        step = max(1, src_cy.size // 2500)
        src_cy = src_cy[::step]
        src_cx = src_cx[::step]

    # Extract source patches: (N_src, patch_size, patch_size, 3)
    src_patches = np.stack(
        [
            rgb[cy - half : cy + half + 1, cx - half : cx + half + 1]
            for cy, cx in zip(src_cy, src_cx)
        ],
        axis=0,
    )

    # Criminisi structure-guided priority loop
    max_iters = int(cur_mask.sum()) + 1
    iters = 0
    core = 1  # 3x3 center commit avoids blocky seams
    while np.any(cur_mask) and iters < max_iters:
        iters += 1
        eroded = _binary_erode_step(cur_mask)
        boundary = cur_mask & (~eroded)
        by, bx = np.where(boundary)
        if by.size == 0:
            break

        # Compute luminance gradient and mask boundary normal for structure priority
        lum = 0.299 * p_work[:, :, 0] + 0.587 * p_work[:, :, 1] + 0.114 * p_work[:, :, 2]
        gy, gx = np.gradient(lum)
        ny, nx = np.gradient(p_known.astype(np.float32))

        # Score boundary pixels: confidence * (|isophote . normal| + eps)
        best_score = -1.0
        best_py, best_px = int(by[0]), int(bx[0])
        for py, px in zip(by, bx):
            ty, tx = py + half, px + half
            target_known = p_known[ty - half : ty + half + 1, tx - half : tx + half + 1]
            conf = float(target_known.mean())
            # Isophote vector is (-gy, gx) rotated 90 deg from gradient -> |gx*nx + gy*ny|
            # Wait: isophote is perpendicular to (gx, gy), i.e. (-gy, gx).
            # Dot product with normal (nx, ny) is | -gy*nx + gx*ny |.
            # Use max gradient in the known 3x3 neighborhood around (ty, tx)
            loc_known = p_known[ty - 1 : ty + 2, tx - 1 : tx + 2]
            if np.any(loc_known):
                lgx = gx[ty - 1 : ty + 2, tx - 1 : tx + 2][loc_known]
                lgy = gy[ty - 1 : ty + 2, tx - 1 : tx + 2][loc_known]
                idx_m = int(np.argmax(lgx * lgx + lgy * lgy))
                iso_x, iso_y = -float(lgy[idx_m]), float(lgx[idx_m])
            else:
                iso_x, iso_y = 0.0, 0.0
            norm_len = float(np.hypot(nx[ty, tx], ny[ty, tx])) + 1e-6
            data = abs(iso_x * float(nx[ty, tx]) + iso_y * float(ny[ty, tx])) / (255.0 * norm_len)
            score = conf * (data + 0.02)
            if score > best_score:
                best_score = score
                best_py, best_px = int(py), int(px)

        py, px = best_py, best_px
        ty, tx = py + half, px + half
        target_patch = p_work[ty - half : ty + half + 1, tx - half : tx + half + 1]
        target_known = p_known[ty - half : ty + half + 1, tx - half : tx + half + 1]

        if not np.any(target_known):
            cur_mask[py, px] = False
            p_known[ty, tx] = True
            continue

        # Filter source patches within search_radius for spatial coherence
        dist_sq = (src_cy - py) ** 2 + (src_cx - px) ** 2
        near = dist_sq <= (search_radius ** 2)
        cand_patches = src_patches[near] if np.any(near) else src_patches

        diff = cand_patches[:, target_known, :] - target_patch[target_known, :][None, :, :]
        ssd = np.sum(diff * diff, axis=(1, 2))
        best_idx = int(np.argmin(ssd))
        best_patch = cand_patches[best_idx]

        # Update only the inner 3x3 core
        y_start = max(0, py - core)
        y_end = min(h, py + core + 1)
        x_start = max(0, px - core)
        x_end = min(w, px + core + 1)

        ly0, ly1 = y_start - (py - half), patch_size - ((py + half + 1) - y_end)
        lx0, lx1 = x_start - (px - half), patch_size - ((px + half + 1) - x_end)

        patch_fill_mask = cur_mask[y_start:y_end, x_start:x_end]
        if np.any(patch_fill_mask):
            best_sub = best_patch[ly0:ly1, lx0:lx1]
            work[y_start:y_end, x_start:x_end][patch_fill_mask] = best_sub[patch_fill_mask]
            p_work[
                y_start + half : y_end + half, x_start + half : x_end + half
            ][patch_fill_mask] = best_sub[patch_fill_mask]
            cur_mask[y_start:y_end, x_start:x_end] = False
            p_known[y_start + half : y_end + half, x_start + half : x_end + half] = True

    out = image.copy()
    out[y0:y1, x0:x1, :3] = np.clip(work, 0, 255).astype(np.uint8)
    return out


def remove_alpha_watermark(
    image: np.ndarray,
    mask: np.ndarray,
    watermark_color: tuple[int, int, int] | None = None,
    alpha: float | None = None,
) -> np.ndarray:
    """Invert semi-transparent alpha-blended watermarks while preserving underlying detail.

    Assumes forward model: I_obs = (1 - alpha) * I_orig + alpha * W_color.
    """
    if not np.any(mask):
        return image.copy()

    bbox = _mask_bbox(mask, pad=16)
    if bbox is None:
        return image.copy()
    y0, y1, x0, x1 = bbox

    rgb = image[y0:y1, x0:x1, :3].astype(np.float32)
    sub_mask = mask[y0:y1, x0:x1]

    ring = _binary_dilate_step(_binary_dilate_step(_binary_dilate_step(sub_mask))) & (~sub_mask)
    if not np.any(ring):
        return inpaint_harmonic_multiscale(image, mask)

    bg_mean = rgb[ring].mean(axis=0)
    fg_mean = rgb[sub_mask].mean(axis=0)

    if watermark_color is None:
        # Infer whether watermark is brighter (e.g. white) or darker than background
        if float(fg_mean.mean()) >= float(bg_mean.mean()):
            w_col = np.array([255.0, 255.0, 255.0], dtype=np.float32)
        else:
            w_col = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    else:
        w_col = np.array(watermark_color, dtype=np.float32)

    if alpha is None:
        # Estimate alpha from mean shift between ring and watermark interior
        denom = w_col - bg_mean
        valid_ch = np.abs(denom) > 15.0
        if np.any(valid_ch):
            est = np.median((fg_mean[valid_ch] - bg_mean[valid_ch]) / denom[valid_ch])
            est_alpha = float(np.clip(est, 0.05, 0.85))
        else:
            est_alpha = 0.35
    else:
        est_alpha = float(np.clip(alpha, 0.05, 0.90))

    recovered = (rgb - est_alpha * w_col[None, None, :]) / (1.0 - est_alpha)
    recovered = np.clip(recovered, 0.0, 255.0)

    feather = _feather_mask(sub_mask, radius=0.8)[:, :, None]
    # Blend only inside mask (with slight feather)
    blend_weight = np.where(sub_mask[:, :, None], 1.0, feather * 0.5)
    final_rgb = blend_weight * recovered + (1.0 - blend_weight) * rgb

    out = image.copy()
    out[y0:y1, x0:x1, :3] = np.clip(final_rgb, 0, 255).astype(np.uint8)
    return out


_LAMA_INSTANCE = None


def is_ai_available() -> bool:
    """Return True if optional AI inpainting (`simple-lama-inpainting`) is installed."""
    try:
        import simple_lama_inpainting  # noqa: F401
        return True
    except ImportError:
        return False


def _get_lama_model():
    global _LAMA_INSTANCE
    if _LAMA_INSTANCE is None:
        try:
            from simple_lama_inpainting import SimpleLama
        except ImportError as exc:
            raise RuntimeError(
                "AI mode requires 'simple-lama-inpainting'. "
                "Install it with: pip install simple-lama-inpainting"
            ) from exc
        _LAMA_INSTANCE = SimpleLama()
    return _LAMA_INSTANCE


def inpaint_ai(
    image: np.ndarray,
    mask: np.ndarray,
    pad: int = 128,
) -> np.ndarray:
    """AI-powered inpainting using LaMa (`simple-lama-inpainting`).

    Crops a padded context window around the watermark for fast inference even on
    high-resolution images, then composites the result back seamlessly.
    """
    if not np.any(mask):
        return image.copy()

    bbox = _mask_bbox(mask, pad=pad)
    if bbox is None:
        return image.copy()
    y0, y1, x0, x1 = bbox

    model = _get_lama_model()
    crop_rgb = image[y0:y1, x0:x1, :3]
    crop_mask = mask[y0:y1, x0:x1]

    pil_img = Image.fromarray(crop_rgb, mode="RGB")
    pil_mask = Image.fromarray((crop_mask.astype(np.uint8) * 255), mode="L")
    res_pil = model(pil_img, pil_mask)
    if res_pil.size != pil_img.size:
        res_pil = res_pil.resize(pil_img.size, Image.Resampling.BILINEAR)
    res_arr = np.asarray(res_pil.convert("RGB"), dtype=np.uint8)

    out = image.copy()
    # Composite only inside a slightly feathered mask so unmasked pixels stay untouched
    alpha = _feather_mask(crop_mask, radius=1.0)[:, :, None]
    blended = alpha * res_arr.astype(np.float32) + (1.0 - alpha) * crop_rgb.astype(np.float32)
    out[y0:y1, x0:x1, :3] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def inpaint_gemini(
    image: np.ndarray,
    cx: int | None = None,
    cy: int | None = None,
    radius: int | None = None,
    min_score: float = 0.18,
) -> tuple[np.ndarray, bool]:
    """Remove a Gemini 4-pointed sparkle watermark via Reverse Alpha Blending.

    Preserves underlying stripes, fabric weave, and intricate patterns without
    blurring or neural model downloads.

    Returns:
        ``(cleaned_image, detected)`` where ``detected`` is False if no Gemini
        sparkle was found.
    """
    from .detect import build_gemini_star_shape, detect_gemini_watermark

    if cx is None or cy is None or radius is None:
        det = detect_gemini_watermark(image, min_score=min_score)
        if det is None:
            return image.copy(), False
        cx0, cy0, r0, _ = det
    else:
        cx0, cy0, r0 = cx, cy, radius

    h, w = image.shape[:2]
    pad = int(r0 * 1.6) + 12
    y0, y1 = max(0, cy0 - pad), min(h, cy0 + pad + 1)
    x0, x1 = max(0, cx0 - pad), min(w, cx0 + pad + 1)

    has_alpha = image.shape[2] == 4
    crop = image[y0:y1, x0:x1, :3].astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    lum = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
    gy, gx = np.gradient(lum)
    # Exclude bright white pixels (> 205) so white embroidery/stripes do not pull R outward
    gate = (lum < 205.0).astype(np.float32)

    # Sub-window refinement of (cx, cy, r, power) for exact boundary alignment
    best_geom = (-1e9, cx0, cy0, float(r0), 0.68)
    dr_list = (-2, -1, 0, 1, 2) if r0 < 35 else (-3, -1, 0, 1, 3)
    for c_x in (cx0 - 1, cx0, cx0 + 1):
        for c_y in (cy0 - 1, cy0, cy0 + 1):
            for dr in dr_list:
                r = float(max(6, r0 + dr))
                for p in (0.64, 0.68, 0.72):
                    s = build_gemini_star_shape(yy, xx, float(c_x), float(c_y), r, p, feather=1.0)
                    sy, sx = np.gradient(s)
                    snorm = float(np.sqrt(np.sum(sx * sx + sy * sy))) + 1e-6
                    dot = float(np.sum((gx * sx + gy * sy) * gate)) / snorm
                    if dot > best_geom[0]:
                        best_geom = (dot, c_x, c_y, r, p)

    _, rx_c, ry_c, r_opt, p_opt = best_geom

    # Estimate watermark alpha across 24 angular sectors, rejecting high-variance crossings
    dx = np.abs(xx - rx_c) / r_opt
    dy = np.abs(yy - ry_c) / r_opt
    dist = (dx ** p_opt) + (dy ** p_opt)
    in_band = (dist >= 0.45) & (dist <= 0.88)
    out_band = (dist >= 1.12) & (dist <= 1.50)
    ang = np.arctan2(yy - ry_c, xx - rx_c)
    ests = []
    for k in range(24):
        a0 = -np.pi + k * (2.0 * np.pi / 24.0)
        sec = (ang >= a0) & (ang < a0 + 2.0 * np.pi / 24.0)
        si, so = in_band & sec, out_band & sec
        if np.sum(si) >= 3 and np.sum(so) >= 3:
            px_in, px_out = crop[si], crop[so]
            if float(np.std(px_in)) < 40.0 and float(np.std(px_out)) < 40.0:
                m_in = np.median(px_in, axis=0)
                m_out = np.median(px_out, axis=0)
                denom = 255.0 - m_out
                if np.all(denom > 40.0):
                    val = float(np.median((m_in - m_out) / denom))
                    if 0.18 <= val <= 0.50:
                        ests.append(val)
    alpha = float(np.clip(np.median(ests), 0.28, 0.45)) if ests else 0.38

    s0 = build_gemini_star_shape(yy, xx, float(rx_c), float(ry_c), r_opt, p_opt, feather=1.0)
    if r_opt >= 40:
        blur_rad = r_opt / 32.0
        s = (
            np.asarray(
                Image.fromarray((s0 * 255.0).astype(np.uint8), mode="L").filter(
                    ImageFilter.GaussianBlur(blur_rad)
                ),
                dtype=np.float32,
            )
            / 255.0
        )
    else:
        s = s0
    a_map = (alpha * s)[:, :, None]
    rec_rgb = np.clip((crop - a_map * 255.0) / np.maximum(1.0 - a_map, 0.15), 0.0, 255.0)

    # Gentle anti-aliasing blend strictly on the 1px transition rim for small stars
    if r_opt < 40:
        sy, sx = np.gradient(s)
        rim = (s > 0.04) & (s < 0.84)
        if np.any(rim):
            blurred = np.asarray(
                Image.fromarray(rec_rgb.astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7)),
                dtype=np.float32,
            )
            rim_w = np.clip(np.hypot(sx, sy) * 1.25, 0.0, 0.6) * rim
            rec_rgb = rim_w[:, :, None] * blurred + (1.0 - rim_w[:, :, None]) * rec_rgb

    out = image.copy()
    out[y0:y1, x0:x1, :3] = np.clip(rec_rgb, 0, 255).astype(np.uint8)
    if has_alpha:
        out[y0:y1, x0:x1, 3] = image[y0:y1, x0:x1, 3]
    return out, True


def remove_watermark(
    image: np.ndarray,
    mask: np.ndarray,
    mode: str = "auto",
    **kwargs,
) -> np.ndarray:
    """Unified entry point for watermark removal.

    Args:
        image: HxWxC uint8 image array.
        mask: HxW boolean mask array.
        mode: One of ``'auto'`` (tries Gemini Reverse Alpha Blending, then AI if
              installed, else harmonic), ``'gemini'``, ``'ai'``, ``'harmonic'``,
              ``'patch'``, or ``'alpha'``.
    """
    if mode == "auto":
        cleaned_gem, found = inpaint_gemini(image)
        if found:
            return cleaned_gem
        if is_ai_available():
            return inpaint_ai(image, mask)
        return inpaint_harmonic_multiscale(image, mask, **kwargs)
    if mode == "gemini":
        cleaned_gem, found = inpaint_gemini(image)
        if found:
            return cleaned_gem
        return remove_alpha_watermark(image, mask)
    if mode == "ai":
        return inpaint_ai(image, mask)
    if mode == "harmonic":
        return inpaint_harmonic_multiscale(image, mask, **kwargs)
    if mode == "patch":
        return inpaint_patch(image, mask, **kwargs)
    if mode == "alpha":
        return remove_alpha_watermark(image, mask, **kwargs)
    raise ValueError(
        f"Unknown removal mode: {mode!r}. Expected 'auto', 'gemini', 'ai', 'harmonic', 'patch', or 'alpha'."
    )
