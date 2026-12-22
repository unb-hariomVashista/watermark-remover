"""Command-line interface for batch and single-image watermark removal."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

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
from .inpaint import inpaint_gemini, is_ai_available, remove_watermark

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}


def _collect_images(input_path: Path, recursive: bool) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {input_path.suffix}")
        return [input_path]
    if input_path.is_dir():
        pattern = "**/*" if recursive else "*"
        files = [
            p
            for p in sorted(input_path.glob(pattern))
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        return files
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def _parse_rgb(color_str: str | None) -> tuple[int, int, int] | None:
    if not color_str:
        return None
    parts = [int(x.strip()) for x in color_str.split(",")]
    if len(parts) != 3 or any(not (0 <= v <= 255) for v in parts):
        raise ValueError(f"Color must be 'R,G,B' with values 0..255, got {color_str!r}")
    return parts[0], parts[1], parts[2]


def _resolve_output_path(
    src: Path,
    input_root: Path,
    output_arg: Path | None,
    is_single_file: bool,
) -> Path:
    if is_single_file:
        if output_arg is None:
            return src.with_name(f"{src.stem}_clean{src.suffix}")
        if output_arg.is_dir() or str(output_arg).endswith(("/", "\\")):
            return output_arg / src.name
        return output_arg

    # Batch directory mode
    out_root = output_arg if output_arg is not None else (input_root / "cleaned")
    rel = src.relative_to(input_root)
    return out_root / rel


def _save_image(im_array: np.ndarray, dest: Path, mode: str, quality: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    pil_out = Image.fromarray(im_array, mode=mode)
    suffix = dest.suffix.lower()
    save_kwargs: dict = {}
    if suffix in {".jpg", ".jpeg"}:
        if pil_out.mode == "RGBA":
            pil_out = pil_out.convert("RGB")
        save_kwargs["quality"] = quality
        save_kwargs["subsampling"] = 0
    elif suffix == ".webp":
        save_kwargs["quality"] = quality
    pil_out.save(dest, **save_kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="remove-watermark",
        description="Lightweight, fast CLI & batch watermark remover for images.",
    )
    parser.add_argument("input", type=Path, help="Input image file or directory of images.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output file or directory (default: <file>_clean.<ext> or <dir>/cleaned/).",
    )

    target = parser.add_argument_group("Watermark targeting")
    target.add_argument("--mask", type=Path, default=None, help="Path to mask image (white = remove).")
    target.add_argument(
        "--region",
        type=str,
        default=None,
        help="Bounding box 'x,y,w,h' in pixels or percentages (e.g. '80%%,85%%,18%%,12%%').",
    )
    target.add_argument(
        "--corner",
        choices=["top-left", "top-right", "bottom-left", "bottom-right", "center"],
        default=None,
        help="Named corner/center region to target.",
    )
    target.add_argument(
        "--corner-size",
        type=str,
        default="18%x15%",
        help="Size 'WxH' for --corner (default: 18%%x15%%).",
    )
    target.add_argument(
        "--corner-margin",
        type=str,
        default="2%",
        help="Margin from edge for --corner (default: 2%%).",
    )
    target.add_argument(
        "--auto",
        action="store_true",
        help="Auto-detect watermark on each image (combine with --region/--corner to restrict search).",
    )
    target.add_argument(
        "--auto-batch",
        action="store_true",
        help="Auto-detect a static watermark shared across a batch of images.",
    )
    target.add_argument(
        "--sensitivity",
        type=float,
        default=0.5,
        help="Auto-detection sensitivity 0.0..1.0 (default: 0.5).",
    )
    target.add_argument(
        "--dilate",
        type=int,
        default=2,
        help="Expand mask outward by N pixels to cover anti-aliased edges (default: 2).",
    )

    algo = parser.add_argument_group("Removal algorithm")
    algo.add_argument(
        "--mode",
        choices=["auto", "gemini", "ai", "harmonic", "patch", "alpha"],
        default="auto",
        help="Removal algorithm: auto (Gemini Reverse-Alpha -> AI -> harmonic), gemini, ai, harmonic, patch, or alpha.",
    )
    algo.add_argument(
        "--iterations",
        type=int,
        default=35,
        help="Diffusion iterations per scale for harmonic mode (default: 35).",
    )
    algo.add_argument(
        "--patch-size",
        type=int,
        default=7,
        help="Patch size for patch mode (default: 7).",
    )
    algo.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Fixed watermark opacity (0.05..0.90) for alpha mode (auto-estimated if omitted).",
    )
    algo.add_argument(
        "--watermark-color",
        type=str,
        default=None,
        help="Watermark RGB color 'R,G,B' for alpha mode (auto-estimated if omitted).",
    )

    batch = parser.add_argument_group("Batch & output options")
    batch.add_argument("-r", "--recursive", action="store_true", help="Recurse into subdirectories.")
    batch.add_argument("--quality", type=int, default=95, help="JPEG/WebP output quality (default: 95).")
    batch.add_argument(
        "--save-masks",
        type=Path,
        default=None,
        help="Optional directory to save generated binary masks for inspection.",
    )
    batch.add_argument(
        "--dry-run",
        action="store_true",
        help="Run detection without writing cleaned images.",
    )
    batch.add_argument("-q", "--quiet", action="store_true", help="Suppress progress output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    has_explicit_target = any([args.mask, args.region, args.corner, args.auto, args.auto_batch])
    if not has_explicit_target:
        args.corner = "bottom-right"
        args.auto = True

    try:
        images = _collect_images(args.input, args.recursive)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not images:
        print(f"No supported images found in {args.input}", file=sys.stderr)
        return 1

    is_single = args.input.is_file()
    wm_color = _parse_rgb(args.watermark_color)

    if args.mode == "ai" and not is_ai_available():
        print(
            "Error: --mode ai requires 'simple-lama-inpainting'. "
            "Install it with: pip install simple-lama-inpainting",
            file=sys.stderr,
        )
        return 1

    # Exclude output directory if it's inside input directory
    out_dir_resolved = (
        (args.output if args.output is not None else (args.input / "cleaned")).resolve()
        if not is_single
        else None
    )
    if out_dir_resolved is not None:
        images = [p for p in images if out_dir_resolved not in p.resolve().parents]

    batch_mask: np.ndarray | None = None
    batch_mask_size: tuple[int, int] | None = None
    if args.auto_batch:
        if len(images) < 2:
            print("Error: --auto-batch requires at least 2 images.", file=sys.stderr)
            return 1
        if not args.quiet:
            print(f"Detecting shared watermark across {min(len(images), 20)} sample images...")
        batch_mask, batch_mask_size = detect_batch_consensus(
            images, sensitivity=args.sensitivity
        )
        if not args.quiet:
            pct = 100.0 * float(batch_mask.mean())
            print(f"Batch consensus mask covers {pct:.2f}% of image area.")

    t0 = time.perf_counter()
    processed = 0
    skipped = 0

    for idx, img_path in enumerate(images, start=1):
        with Image.open(img_path) as im:
            orig_mode = "RGBA" if im.mode == "RGBA" else "RGB"
            pil_img = im.convert(orig_mode)
            arr = np.asarray(pil_img, dtype=np.uint8)
            size = pil_img.size  # (W, H)

        # Fast path: Gemini Reverse Alpha Blending (preserves stripes/textures with zero blur)
        use_gemini = (args.mode == "gemini") or (
            args.mode == "auto" and not args.mask and not args.region and not args.auto_batch
        )
        if use_gemini:
            det = detect_gemini_watermark(arr)
            if det is not None:
                cx, cy, r, sc = det
                if args.save_masks is not None:
                    args.save_masks.mkdir(parents=True, exist_ok=True)
                    yy, xx = np.mgrid[0 : size[1], 0 : size[0]]
                    star_u8 = (
                        build_gemini_star_shape(yy, xx, float(cx), float(cy), float(r), 0.70) * 255
                    ).astype(np.uint8)
                    Image.fromarray(star_u8, mode="L").save(
                        args.save_masks / f"{img_path.stem}_mask.png"
                    )
                if args.dry_run:
                    processed += 1
                    if not args.quiet:
                        print(
                            f"[{idx}/{len(images)}] {img_path.name}: dry-run Gemini star at ({cx},{cy}) R={r} score={sc:.2f}."
                        )
                    continue
                cleaned, _ = inpaint_gemini(arr, cx=cx, cy=cy, radius=r)
                dest = _resolve_output_path(img_path, args.input, args.output, is_single)
                _save_image(cleaned, dest, orig_mode, args.quality)
                processed += 1
                if not args.quiet:
                    print(
                        f"[{idx}/{len(images)}] {img_path.name} (Gemini reverse-alpha at {cx},{cy}) -> {dest}"
                    )
                continue

        # Build generic mask
        mask = np.zeros((size[1], size[0]), dtype=bool)
        if args.mask is not None:
            mask |= load_mask(args.mask, size)
        if args.region is not None:
            mask |= mask_from_region(size, args.region)
        if args.corner is not None:
            mask |= mask_from_corner(size, args.corner, args.corner_size, args.corner_margin)
        if batch_mask is not None:
            if size != batch_mask_size:
                m_pil = Image.fromarray((batch_mask.astype(np.uint8) * 255), mode="L")
                resized = m_pil.resize(size, Image.Resampling.NEAREST)
                mask |= np.asarray(resized, dtype=np.uint8) > 127
            else:
                mask |= batch_mask

        if args.auto:
            search_region = mask if (args.region or args.corner or args.mask) else None
            mask = detect_watermark_auto(
                arr, search_mask=search_region, sensitivity=args.sensitivity
            )

        if args.dilate > 0 and np.any(mask):
            mask = dilate_mask(mask, radius=args.dilate)

        if args.save_masks is not None:
            args.save_masks.mkdir(parents=True, exist_ok=True)
            mask_out = args.save_masks / f"{img_path.stem}_mask.png"
            Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(mask_out)

        if not np.any(mask):
            skipped += 1
            if not args.quiet:
                print(f"[{idx}/{len(images)}] {img_path.name}: no watermark detected, skipping.")
            continue

        if args.dry_run:
            processed += 1
            if not args.quiet:
                pct = 100.0 * float(mask.mean())
                print(f"[{idx}/{len(images)}] {img_path.name}: dry-run mask {pct:.2f}%.")
            continue

        kwargs: dict = {}
        if args.mode in {"auto", "harmonic"} and not (args.mode == "auto" and is_ai_available()):
            kwargs["iterations"] = args.iterations
        elif args.mode == "patch":
            kwargs["patch_size"] = args.patch_size
        elif args.mode == "alpha":
            kwargs["alpha"] = args.alpha
            kwargs["watermark_color"] = wm_color

        cleaned = remove_watermark(arr, mask, mode=args.mode, **kwargs)
        dest = _resolve_output_path(img_path, args.input, args.output, is_single)
        _save_image(cleaned, dest, orig_mode, args.quality)
        processed += 1

        if not args.quiet:
            print(f"[{idx}/{len(images)}] {img_path.name} -> {dest}")

    elapsed = time.perf_counter() - t0
    if not args.quiet:
        print(f"Done: {processed} processed, {skipped} skipped in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
