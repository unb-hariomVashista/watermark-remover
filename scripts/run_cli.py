"""CLI tool for deterministic single-image or batch-folder Gemini sparkle removal."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core import DEFAULT_ASSETS_DIR, remove_sparkle  # noqa: E402

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}


def collect_images(input_path: Path, recursive: bool = False) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {input_path.suffix}")
        return [input_path]
    if input_path.is_dir():
        pattern = "**/*" if recursive else "*"
        return [
            p
            for p in sorted(input_path.glob(pattern))
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def resolve_output_path(
    src: Path,
    input_root: Path,
    output_arg: Path | None,
    is_single_file: bool,
) -> Path:
    if is_single_file:
        if output_arg is None:
            return src.with_name(f"{src.stem}_clean.png")
        if output_arg.is_dir() or str(output_arg).endswith(("/", "\\")):
            return output_arg / f"{src.stem}.png"
        return output_arg

    out_root = output_arg if output_arg is not None else (input_root / "cleaned")
    rel = src.relative_to(input_root)
    return (out_root / rel).with_suffix(".png")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="remove-sparkle",
        description="Deterministic inverse-alpha Gemini sparkle watermark remover CLI.",
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input image file or folder.")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Output file or folder (lossless PNG).")
    parser.add_argument("--preset", type=str, default="auto", choices=["auto", "small", "large"])
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    parser.add_argument("--align-search", type=int, default=3, help="±px alignment search radius (0 to disable).")
    parser.add_argument("--no-dering", action="store_true", help="Disable bilateral de-ringing along alpha rim.")
    parser.add_argument("-r", "--recursive", action="store_true", help="Process directories recursively.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    is_single = args.input.is_file()
    files = collect_images(args.input, recursive=args.recursive)
    if not files:
        print(f"No supported images found at {args.input}", file=sys.stderr)
        return 1

    for idx, src in enumerate(files, start=1):
        img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {src}")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        cleaned = remove_sparkle(
            img,
            preset=None if args.preset == "auto" else args.preset,
            assets_dir=args.assets_dir,
            align_search=args.align_search,
            dering=not args.no_dering,
        )

        dest = resolve_output_path(src, args.input, args.output, is_single_file=is_single)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(dest), cleaned):
            raise OSError(f"Failed to write output image: {dest}")
        print(f"[{idx}/{len(files)}] Saved {dest}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
