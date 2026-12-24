"""Core ROI locator, multi-tier (S, M) lookup, inverse-alpha inversion, and JPEG de-ringing."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

PresetName = Literal["small", "large"]

PRESET_ROI_SIZES: dict[PresetName, int] = {
    "small": 160,  # Covers 48x48 sparkle up to ~112px bottom-right margin
    "large": 360,  # Covers ~96-104px sparkle up to ~256px bottom-right margin
}

# Known Gemini sparkle (size S, edge margin M) pairs across resolution tiers and variants:
# top-left corner is (W - M - S, H - M - S).
GEMINI_LAYOUT_TIERS: tuple[tuple[int, int], ...] = (
    (48, 32),    # Standard 0.5K / 1K (W <= 1024 or H <= 1024)
    (46, 32),    # 1408 x 768 (16:9 1K)
    (48, 96),    # 1024 x 1024 (1:1 1K)
    (96, 64),    # Standard 2K / 4K (W > 1024 and H > 1024)
    (96, 96),    # Deeper-inset 2K (e.g. 2048 x 2048 / 2400 x 1792)
    (96, 192),   # 2816 x 1536 (16:9 2K)
    (136, 273),  # 2048 x 2048 deeper-inset 2K variant
)

ALPHA_THRESHOLD = 0.015
DEFAULT_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


def select_preset(width: int, height: int, preset: str | None = None) -> PresetName:
    """Select ``'large'`` when both dimensions exceed 1024px, else ``'small'``."""
    if preset is not None and preset != "auto":
        if preset not in PRESET_ROI_SIZES:
            raise ValueError(f"Unsupported preset {preset!r}; expected 'small' or 'large'.")
        return preset  # type: ignore[return-value]
    return "large" if (width > 1024 and height > 1024) else "small"


def _prioritized_tier_candidates(width: int, height: int) -> list[tuple[int, int]]:
    """Order known ``(S, M)`` layout candidates by relevance to ``(width, height)``."""
    is_large = width > 1024 and height > 1024
    primary = (96, 64) if is_large else (48, 32)
    small_tiers = [t for t in GEMINI_LAYOUT_TIERS if t[0] <= 64]
    large_tiers = [t for t in GEMINI_LAYOUT_TIERS if t[0] > 64]
    ordered = ([primary] + large_tiers + small_tiers) if is_large else ([primary] + small_tiers + large_tiers)
    deduped: list[tuple[int, int]] = []
    for item in ordered:
        if item not in deduped and (item[0] + item[1]) <= min(width, height):
            deduped.append(item)
    return deduped


@lru_cache(maxsize=8)
def _load_calibration_cached(
    assets_dir_str: str,
    preset: PresetName,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int] | None]:
    assets_path = Path(assets_dir_str)
    alpha_path = assets_path / f"{preset}_alpha.npy"
    color_path = assets_path / f"{preset}_color.npy"
    if not alpha_path.is_file() or not color_path.is_file():
        raise FileNotFoundError(
            f"Calibrated maps for preset {preset!r} not found in {assets_path}. "
            f"Run scripts/calibrate.py first to generate {alpha_path.name} and {color_path.name}."
        )

    alpha = np.load(alpha_path).astype(np.float32)
    color = np.load(color_path).astype(np.float32)
    if alpha.ndim != 2 or alpha.shape[0] != alpha.shape[1]:
        raise ValueError(f"Expected square 2D array for {alpha_path.name}, got {alpha.shape}")
    if color.shape != (alpha.shape[0], alpha.shape[1], 3):
        raise ValueError(
            f"Expected {color_path.name} shape {(alpha.shape[0], alpha.shape[1], 3)}, got {color.shape}"
        )

    ref_dims: tuple[int, int] | None = None
    meta_path = assets_path / f"{preset}_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ref_w = meta.get("ref_width")
        ref_h = meta.get("ref_height")
        if isinstance(ref_w, int) and isinstance(ref_h, int) and ref_w > 0 and ref_h > 0:
            ref_dims = (ref_w, ref_h)

    alpha.setflags(write=False)
    color.setflags(write=False)
    return alpha, color, ref_dims


def load_calibration(
    preset: PresetName,
    assets_dir: str | Path = DEFAULT_ASSETS_DIR,
) -> tuple[np.ndarray, np.ndarray]:
    """Load calibrated ``(alpha, color)`` arrays for ``preset`` from ``assets_dir``."""
    alpha, color, _ = _load_calibration_cached(str(Path(assets_dir).resolve()), preset)
    return alpha, color


def _load_calibration_with_fallback(
    preferred: PresetName,
    assets_dir: str | Path,
    allow_fallback: bool,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int] | None]:
    resolved = str(Path(assets_dir).resolve())
    try:
        return _load_calibration_cached(resolved, preferred)
    except FileNotFoundError:
        if not allow_fallback:
            raise
        other: PresetName = "large" if preferred == "small" else "small"
        try:
            return _load_calibration_cached(resolved, other)
        except FileNotFoundError:
            return _load_calibration_cached(resolved, preferred)


def clear_calibration_cache() -> None:
    """Clear cached calibration arrays (useful after re-calibrating in-process)."""
    _load_calibration_cached.cache_clear()


def _invert_alpha(roi_bgr: np.ndarray, alpha: np.ndarray, color: np.ndarray) -> np.ndarray:
    """Solve ``I_clean = (I_wm - alpha * W) / (1 - alpha)`` in float32."""
    denom = np.maximum(1.0 - alpha[..., None], 0.05)
    recovered = (roi_bgr.astype(np.float32) - alpha[..., None] * color) / denom
    return np.clip(recovered, 0.0, 255.0)


def _active_bbox(alpha: np.ndarray, pad: int = 2) -> tuple[int, int, int, int] | None:
    """Return tight padded ``(y0, y1, x0, x1)`` bounding box of active alpha pixels."""
    ys, xs = np.where(alpha > ALPHA_THRESHOLD)
    if ys.size == 0:
        return None
    r = alpha.shape[0]
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(r, int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(r, int(xs.max()) + 1 + pad)
    return y0, y1, x0, x1


def _extract_sprite(alpha: np.ndarray, color: np.ndarray, pad: int = 0) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract tight crop of the sparkle sprite from calibrated ``(alpha, color)`` arrays."""
    bbox = _active_bbox(alpha, pad=pad)
    if bbox is None:
        return None
    y0, y1, x0, x1 = bbox
    return alpha[y0:y1, x0:x1], color[y0:y1, x0:x1]


def _resize_patch(
    alpha: np.ndarray,
    color: np.ndarray,
    target_h: int,
    target_w: int,
) -> tuple[np.ndarray, np.ndarray]:
    interp_a = cv2.INTER_AREA if target_h < alpha.shape[0] else cv2.INTER_LINEAR
    a_s = cv2.resize(alpha, (target_w, target_h), interpolation=interp_a)
    a_s = np.where(a_s < ALPHA_THRESHOLD, 0.0, np.clip(a_s, 0.0, 1.0)).astype(np.float32)
    c_s = cv2.resize(color, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    c_s = np.clip(c_s, 0.0, 255.0).astype(np.float32)
    return a_s, c_s


def _gradient_energy(patch: np.ndarray, mask: np.ndarray) -> float:
    p = patch.astype(np.float32, copy=False)
    gx = np.abs(p[:, 1:, :] - p[:, :-1, :]).sum(axis=2)
    gy = np.abs(p[1:, :, :] - p[:-1, :, :]).sum(axis=2)
    mx = mask[:, 1:] & mask[:, :-1]
    my = mask[1:, :] & mask[:-1, :]
    return float(gx[mx].sum() + gy[my].sum())


def _four_quadrant_score(
    lum_patch: np.ndarray,
    alpha_patch: np.ndarray,
) -> float:
    """Compute 4-quadrant gradient NCC between ``lum_patch`` and ``alpha_patch``."""
    py, px = np.gradient(lum_patch.astype(np.float32, copy=False))
    ay, ax = np.gradient(alpha_patch.astype(np.float32, copy=False))
    h, w = alpha_patch.shape
    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.mgrid[0:h, 0:w]
    g2 = px * px + py * py
    scores = []
    for qm in ((yy < cy) & (xx < cx), (yy < cy) & (xx >= cx), (yy >= cy) & (xx < cx), (yy >= cy) & (xx >= cx)):
        qax = ax * qm
        qay = ay * qm
        qn = float(np.sqrt(np.sum(qax * qax + qay * qay))) + 1e-6
        dot = float(np.sum(px * qax + py * qay))
        qmask = (np.hypot(qax, qay) > 0.004) & qm
        loc_g2 = max(float(g2[qmask].sum()) if np.any(qmask) else 0.0, 400.0)
        scores.append(dot / (qn * np.sqrt(loc_g2)))
    scores.sort()
    return 0.45 * scores[0] + 0.35 * scores[1] + 0.20 * scores[2]


def _score_candidate_patch(
    image_bgr: np.ndarray,
    top: int,
    left: int,
    sub_alpha: np.ndarray,
    sub_color: np.ndarray,
    search_radius: int,
) -> tuple[float, float, int, int]:
    """Refine ``(top, left)`` within ``±search_radius`` and return ``(q_score, ratio, y, x)``."""
    dy, dx, ratio = _find_best_shift(
        image_bgr,
        top,
        left,
        sub_alpha,
        sub_color,
        search_radius=search_radius,
    )
    ay0, ax0 = top + dy, left + dx
    patch_bgr = image_bgr[ay0 : ay0 + sub_alpha.shape[0], ax0 : ax0 + sub_alpha.shape[1], :3]
    lum_p = 0.114 * patch_bgr[:, :, 0] + 0.587 * patch_bgr[:, :, 1] + 0.299 * patch_bgr[:, :, 2]
    q_score = _four_quadrant_score(lum_p, sub_alpha)
    return q_score, ratio, ay0, ax0


def _locate_sparkle_bottom_right(
    image_bgr: np.ndarray,
    sprite_alpha: np.ndarray,
) -> tuple[float, int, int, int] | None:
    """Locate the sparkle in the bottom-right region using 4-quadrant gradient correlation."""
    h, w = image_bgr.shape[:2]
    m = min(h, w)
    win = min(max(320, int(m * 0.30)), h, w)
    y0, x0 = h - win, w - win
    crop = image_bgr[y0:, x0:, :3].astype(np.float32)
    lum = 0.114 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.299 * crop[:, :, 2]
    cy_g, cx_g = np.gradient(lum)
    g2 = (cx_g * cx_g + cy_g * cy_g).astype(np.float32)

    min_sz = max(24, (int(round(m * 0.038)) // 4) * 4)
    max_sz = min(win - 8, (int(round(m * 0.095)) // 4) * 4 + 8)
    if min_sz > max_sz:
        return None

    best: tuple[float, int, int, int] | None = None
    for sz in range(min_sz, max_sz + 1, 4):
        ts = cv2.resize(
            sprite_alpha,
            (sz, sz),
            interpolation=cv2.INTER_AREA if sz < sprite_alpha.shape[0] else cv2.INTER_LINEAR,
        )
        ty, tx = np.gradient(ts)
        c = sz / 2.0
        yy, xx = np.mgrid[0:sz, 0:sz]
        q_nccs = []
        for qm in ((yy < c) & (xx < c), (yy < c) & (xx >= c), (yy >= c) & (xx < c), (yy >= c) & (xx >= c)):
            qsx = (tx * qm).astype(np.float32)
            qsy = (ty * qm).astype(np.float32)
            qn = float(np.sqrt(np.sum(qsx * qsx + qsy * qsy))) + 1e-6
            rx = cv2.matchTemplate(cx_g.astype(np.float32), qsx, cv2.TM_CCORR)
            ry = cv2.matchTemplate(cy_g.astype(np.float32), qsy, cv2.TM_CCORR)
            qmask_f = ((np.hypot(qsx, qsy) > 0.004) & qm).astype(np.float32)
            loc_g2 = np.maximum(cv2.matchTemplate(g2, qmask_f, cv2.TM_CCORR), 600.0)
            q_nccs.append((rx + ry) / (qn * np.sqrt(loc_g2)))

        q_sorted = np.sort(np.stack(q_nccs, axis=0), axis=0)
        score_map = 0.45 * q_sorted[0] + 0.35 * q_sorted[1] + 0.20 * q_sorted[2]

        my, mx = np.mgrid[0 : score_map.shape[0], 0 : score_map.shape[1]]
        dist_y = h - (y0 + my + sz / 2.0)
        dist_x = w - (x0 + mx + sz / 2.0)
        diag_ok = (np.abs(dist_x - dist_y) <= max(28, int(0.035 * m))) & (dist_x >= sz * 0.5) & (dist_y >= sz * 0.5)
        score_map = np.where(diag_ok, score_map, -1.0)

        iy, ix = np.unravel_index(np.argmax(score_map), score_map.shape)
        sc = float(score_map[iy, ix])
        if best is None or sc > best[0]:
            best = (sc, sz, y0 + int(iy), x0 + int(ix))
    return best


def _find_best_shift(
    image_bgr: np.ndarray,
    base_y: int,
    base_x: int,
    sub_alpha: np.ndarray,
    sub_color: np.ndarray,
    search_radius: int,
) -> tuple[int, int, float]:
    """Find ``(dy, dx)`` within ``±search_radius`` minimizing residual gradient energy."""
    h, w = image_bgr.shape[:2]
    sub_h, sub_w = sub_alpha.shape
    active = sub_alpha > 0.05
    if not np.any(active):
        return 0, 0, 1.0

    boundary_mask = cv2.dilate(active.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
    zero_patch = image_bgr[base_y : base_y + sub_h, base_x : base_x + sub_w, :3]
    before_zero = _gradient_energy(zero_patch, boundary_mask)
    zero_rec = _invert_alpha(zero_patch, sub_alpha, sub_color)
    best_energy = _gradient_energy(zero_rec, boundary_mask)
    best_ratio = best_energy / max(before_zero, 1.0)
    best_dy, best_dx = 0, 0

    if search_radius <= 0:
        return best_dy, best_dx, best_ratio

    for dy in range(-search_radius, search_radius + 1):
        y = base_y + dy
        if y < 0 or y + sub_h > h:
            continue
        for dx in range(-search_radius, search_radius + 1):
            if dy == 0 and dx == 0:
                continue
            x = base_x + dx
            if x < 0 or x + sub_w > w:
                continue
            cand_patch = image_bgr[y : y + sub_h, x : x + sub_w, :3]
            cand_rec = _invert_alpha(cand_patch, sub_alpha, sub_color)
            energy = _gradient_energy(cand_rec, boundary_mask)
            if energy < best_energy * 0.985 and energy < best_energy:
                before = _gradient_energy(cand_patch, boundary_mask)
                best_energy = energy
                best_ratio = energy / max(before, 1.0)
                best_dy, best_dx = dy, dx

    return best_dy, best_dx, best_ratio


def _tune_alpha_scale(
    patch_bgr: np.ndarray,
    sub_alpha: np.ndarray,
    sub_color: np.ndarray,
) -> float:
    """Estimate multiplicative alpha scale ``k`` where ``dot(grad(rec), grad(alpha)) ≈ 0``."""
    ay, ax = np.gradient(sub_alpha)
    gnorm = float(np.sqrt(np.sum(ax * ax + ay * ay)))
    if gnorm < 1e-4:
        return 1.0

    rec_unit = _invert_alpha(patch_bgr, sub_alpha, sub_color)
    lum_unit = 0.114 * rec_unit[:, :, 0] + 0.587 * rec_unit[:, :, 1] + 0.299 * rec_unit[:, :, 2]
    ry_u, rx_u = np.gradient(lum_unit)
    dot_unit = abs(float(np.sum(rx_u * ax + ry_u * ay))) / gnorm

    # Keep exact calibrated k=1.0 when residual directional gradient is already negligible.
    if dot_unit < 8.0:
        return 1.0

    best_k = 1.0
    best_dot = dot_unit
    candidates_k = (
        0.85, 0.90, 0.95, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40,
        1.45, 1.50, 1.55, 1.60, 1.65, 1.70, 1.75, 1.80, 1.85, 1.90, 1.95,
        2.00, 2.05, 2.10, 2.15, 2.20,
    )
    for k in candidates_k:
        ak = np.clip(sub_alpha * k, 0.0, 0.92)
        rec = _invert_alpha(patch_bgr, ak, sub_color)
        lum_r = 0.114 * rec[:, :, 0] + 0.587 * rec[:, :, 1] + 0.299 * rec[:, :, 2]
        ry, rx = np.gradient(lum_r)
        dot = abs(float(np.sum(rx * ax + ry * ay))) / gnorm
        if dot < best_dot and dot < dot_unit * 0.7:
            best_dot = dot
            best_k = k
    return best_k


def remove_sparkle(
    image_bgr: np.ndarray,
    preset: str | None = None,
    assets_dir: str | Path = DEFAULT_ASSETS_DIR,
    align_search: int = 3,
    dering: bool = True,
) -> np.ndarray:
    """Remove the bottom-right Gemini sparkle watermark using exact inverse alpha compositing.

    Args:
        image_bgr: Input BGR or BGRA ``uint8`` image array of shape ``(H, W, 3)`` or ``(H, W, 4)``.
        preset: Optional ``'small'``, ``'large'``, or ``'auto'``/``None`` (auto-selects by size).
        assets_dir: Directory containing calibrated ``<preset>_alpha.npy`` and ``<preset>_color.npy``.
        align_search: Pixel radius for residual-gradient shift search (default ``3``).
        dering: Apply edge-preserving bilateral filtering on steep alpha perimeter ``(0.05 < alpha < 0.4)``.

    Returns:
        Cleaned ``uint8`` copy with all pixels outside the sparkle mask untouched.
    """
    if image_bgr.ndim != 3 or image_bgr.shape[2] not in (3, 4):
        raise ValueError(f"Expected HxWx3 or HxWx4 image array, got shape {image_bgr.shape}")

    h, w = image_bgr.shape[:2]
    explicit_preset = preset is not None and preset != "auto"
    chosen_preset = select_preset(w, h, preset=preset)
    alpha, color, ref_dims = _load_calibration_with_fallback(
        chosen_preset,
        assets_dir=assets_dir,
        allow_fallback=not explicit_preset,
    )

    # 1. Evaluate calibrated unscaled + proportionally scaled ROI anchors.
    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    seen_sizes: set[int] = set()
    if h >= alpha.shape[0] and w >= alpha.shape[1]:
        candidates.append((alpha, color))
        seen_sizes.add(alpha.shape[0])
    if ref_dims is not None:
        ref_w, ref_h = ref_dims
        for scale in (min(w / float(ref_w), h / float(ref_h)), h / float(ref_h)):
            scaled_size = int(round(alpha.shape[0] * scale))
            if (
                abs(scale - 1.0) > 0.03
                and 24 <= scaled_size <= min(h, w)
                and scaled_size not in seen_sizes
            ):
                candidates.append(_resize_patch(alpha, color, scaled_size, scaled_size))
                seen_sizes.add(scaled_size)

    best_match: tuple[float, float, int, int, np.ndarray, np.ndarray] | None = None
    for cand_alpha, cand_color in candidates:
        bbox = _active_bbox(cand_alpha, pad=2)
        if bbox is None:
            continue
        by0, by1, bx0, bx1 = bbox
        sub_alpha = cand_alpha[by0:by1, bx0:bx1]
        sub_color = cand_color[by0:by1, bx0:bx1]
        base_y = h - cand_alpha.shape[0] + by0
        base_x = w - cand_alpha.shape[1] + bx0
        q_score, ratio, ay0, ax0 = _score_candidate_patch(
            image_bgr, base_y, base_x, sub_alpha, sub_color, search_radius=align_search
        )
        if best_match is None or (q_score - 0.5 * ratio) > (best_match[0] - 0.5 * best_match[1]):
            best_match = (q_score, ratio, ay0, ax0, sub_alpha, sub_color)

    sprite = _extract_sprite(alpha, color, pad=1)

    # 2. If calibrated ROI anchors didn't strongly match, check known (S, M) layout tiers fast.
    if (best_match is None or best_match[0] < 0.45) and sprite is not None:
        t_a, t_c = sprite
        for s_size, margin in _prioritized_tier_candidates(w, h):
            top = h - margin - s_size
            left = w - margin - s_size
            if top < 0 or left < 0:
                continue
            s_a, s_c = _resize_patch(t_a, t_c, s_size, s_size)
            q_score, ratio, ay0, ax0 = _score_candidate_patch(
                image_bgr, top, left, s_a, s_c, search_radius=min(align_search, 2)
            )
            cand_obj = q_score - 0.5 * ratio
            best_obj = (best_match[0] - 0.5 * best_match[1]) if best_match is not None else -1e9
            if q_score >= 0.20 and (best_match is None or cand_obj > best_obj + 0.03):
                best_match = (q_score, ratio, ay0, ax0, s_a, s_c)
                if q_score >= 0.60:
                    break

    # 3. Multi-scale bottom-right search fallback for unlisted layouts.
    if (best_match is None or best_match[0] < 0.35) and sprite is not None:
        t_a, t_c = sprite
        loc = _locate_sparkle_bottom_right(image_bgr, t_a)
        if loc is not None and (best_match is None or loc[0] > best_match[0] + 0.02):
            _, sz0, top0, left0 = loc
            best_loc: tuple[float, float, int, int, np.ndarray, np.ndarray] | None = None
            for dsz in (-2, 0, 2):
                sz = max(24, sz0 + dsz)
                a_s, c_s = _resize_patch(t_a, t_c, sz, sz)
                base_y = max(0, min(h - sz, top0 - dsz // 2))
                base_x = max(0, min(w - sz, left0 - dsz // 2))
                q_score, ratio, cy0, cx0 = _score_candidate_patch(
                    image_bgr, base_y, base_x, a_s, c_s, search_radius=max(2, align_search)
                )
                if best_loc is None or (q_score - 0.5 * ratio) > (best_loc[0] - 0.5 * best_loc[1]):
                    best_loc = (q_score, ratio, cy0, cx0, a_s, c_s)
            if best_loc is not None:
                loc_obj = best_loc[0] - 0.5 * best_loc[1]
                best_obj = (best_match[0] - 0.5 * best_match[1]) if best_match is not None else -1e9
                if best_loc[1] < 1.8 and (best_match is None or loc_obj > best_obj + 0.05):
                    best_match = best_loc

    if best_match is None:
        if not candidates:
            roi_size = alpha.shape[0]
            raise ValueError(
                f"Image dimensions ({w}x{h}) are smaller than {chosen_preset!r} ROI ({roi_size}x{roi_size})."
            )
        return image_bgr.copy()

    _, _, ay0, ax0, sub_alpha, sub_color = best_match
    patch = image_bgr[ay0 : ay0 + sub_alpha.shape[0], ax0 : ax0 + sub_alpha.shape[1], :3]
    k = _tune_alpha_scale(patch, sub_alpha, sub_color)
    if k != 1.0:
        high_mask = sub_alpha > float(sub_alpha.max()) * 0.7
        if np.any(high_mask):
            peak_c = np.median(sub_color[high_mask], axis=0)
            eff_color = np.where(
                sub_alpha[..., None] > ALPHA_THRESHOLD,
                np.maximum(sub_color, peak_c[None, None, :]),
                sub_color,
            ).astype(np.float32)
        else:
            eff_color = sub_color
        a_max = max(float(sub_alpha.max()), 1e-6)
        s_norm = np.clip(sub_alpha / a_max, 0.0, 1.0)
        gamma = 0.7 if k > 1.15 else 1.0
        eff_alpha = np.where(
            sub_alpha > ALPHA_THRESHOLD,
            np.clip((s_norm ** gamma) * a_max * k, 0.0, 0.92),
            0.0,
        ).astype(np.float32)
    else:
        eff_color = sub_color
        eff_alpha = sub_alpha

    recovered = _invert_alpha(patch, eff_alpha, eff_color)

    active = eff_alpha > ALPHA_THRESHOLD
    rec_u8 = np.clip(np.rint(recovered), 0.0, 255.0).astype(np.uint8)
    if dering:
        active_u8 = active.astype(np.uint8)
        if k > 1.15:
            ksz = 7 if sub_alpha.shape[0] >= 72 else 5
        else:
            ksz = 5 if sub_alpha.shape[0] >= 72 else 3
        kernel = np.ones((ksz, ksz), dtype=np.uint8)
        outer = cv2.dilate(active_u8, kernel, iterations=1) > 0
        inner = cv2.erode(active_u8, kernel, iterations=1) > 0
        rim = outer & (~inner)
        if np.any(rim):
            radius = 2.5 if ksz == 7 else (2.0 if ksz == 5 else 1.5)
            rec_u8 = cv2.inpaint(rec_u8, (rim.astype(np.uint8) * 255), radius, cv2.INPAINT_TELEA)
        write_mask = outer
    else:
        write_mask = active

    cleaned_patch = np.where(write_mask[..., None], rec_u8, patch)

    out = image_bgr.copy()
    out[ay0 : ay0 + sub_alpha.shape[0], ax0 : ax0 + sub_alpha.shape[1], :3] = cleaned_patch
    return out
