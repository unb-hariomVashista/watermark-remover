---
name: gemini-sparkle-remover
description: >-
  Deterministically remove Gemini visible 4-pointed sparkle watermarks from
  single images or folders in batch using calibrated inverse alpha compositing
  (zero AI/ML downloads). Use when the user asks to remove Gemini watermarks,
  strip the bottom-right sparkle logo, or clean a folder of Gemini images.
---

# Gemini Sparkle Watermark Remover

Removes visible Gemini bottom-right sparkle watermarks with exact inverse alpha compositing (`I_clean = (I_wm - alpha * W) / (1 - alpha)`), preserving underlying textures and leaving pixels outside the watermark mask untouched. Ships with pre-calibrated assets in [assets/](./assets/) and handles standard, inset, and cross-aspect Gemini layouts automatically.

## Prerequisites

Ensure Python 3.10+ has `numpy` and `opencv-python` installed:

```bash
python3 -c "import cv2, numpy" || pip install numpy opencv-python
```

## Workflow

Run [scripts/run_cli.py](./scripts/run_cli.py) relative to this `SKILL.md` directory:

1. **Clean a single image:**
   ```bash
   python3 <skill_dir>/scripts/run_cli.py --input path/to/image.png --output path/to/cleaned.png
   ```
   *(Omitting `--output` saves `<name>_clean.png` next to the source file.)*

2. **Clean a folder of images in batch:**
   ```bash
   python3 <skill_dir>/scripts/run_cli.py --input path/to/photos --output path/to/cleaned_photos
   ```
   - Add `--recursive` (`-r`) to process nested subfolders.
   - Omitting `--output` saves lossless `.png` outputs to `<input_folder>/cleaned/`.
   - Supported formats: `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`, `.tif`.

3. **Optional flags:**
   - `--preset auto|small|large`: Force preset selection (default `auto`).
   - `--align-search N`: Alignment refinement radius in pixels (default `3`, `0` to disable).
   - `--no-dering`: Disable bilateral rim de-ringing on JPEG inputs.

4. **Recalibrate (only if Gemini updates the sparkle artwork):**
   Generate one solid black and one solid white image in Gemini at the same resolution, then run [scripts/calibrate.py](./scripts/calibrate.py):
   ```bash
   python3 <skill_dir>/scripts/calibrate.py --black black.png --white white.png --preset large
   ```

5. **Verify results:**
   - Confirm exit code `0` and `[i/N] Saved ...` lines for all expected images.
   - Visually inspect a bottom-right crop of the output image(s) to confirm the sparkle is removed with no residual outline or dark artifact.
