---
name: watermark-remover
description: >-
  Remove watermarks (including Gemini 4-pointed sparkle watermarks, corner logos,
  timestamps, and semi-transparent overlays) from single images or folders in batch.
  Use when the user asks to remove a watermark from images, clean a photos folder,
  or strip Gemini/corner watermarks.
---

# Watermark Remover

Lightweight, fast batch watermark removal using NumPy and Pillow (no heavy AI downloads required). Automatically detects Gemini 4-pointed sparkle watermarks in the bottom-right corner and removes them via Reverse Alpha Blending to preserve underlying stripes, weaves, and patterns.

## Prerequisites

Ensure `numpy` and `pillow` are available in Python 3.10+:

```bash
python3 -c "import numpy, PIL" || pip install numpy pillow
```

## Workflow

Run [scripts/remove_watermark.py](./scripts/remove_watermark.py) (located in this skill's `scripts/` directory, relative to this `SKILL.md` file):

1. **Run on a folder or image (default auto mode):**
   Targets the bottom-right corner automatically, applies Gemini Reverse Alpha Blending when a Gemini sparkle is detected, and falls back to AI (if installed) or harmonic diffusion otherwise.
   ```bash
   python3 <skill_dir>/scripts/remove_watermark.py <input_file_or_folder>
   ```
   - Folder input saves cleaned images to `<input_folder>/cleaned/`.
   - Single-file input saves `<name>_clean.<ext>` next to the source file.

2. **Preview masks before writing (optional):**
   ```bash
   python3 <skill_dir>/scripts/remove_watermark.py <input> --dry-run --save-masks ./debug_masks
   ```

3. **Choose a specific mode or region when needed:**
   - **Gemini sparkle only:** `--mode gemini`
   - **Different corner:** `--corner top-left|top-right|bottom-left|bottom-right|center --corner-size 20%x15% --auto`
   - **Explicit mask image (white = remove):** `--mask mask.png --mode alpha` (semi-transparent) or `--mode patch` (textured background)
   - **Exact pixel box:** `--region x,y,w,h --mode patch|harmonic|alpha`
   - **Batch shared static watermark:** `--auto-batch`
   - **Custom output path & recursive scan:** `-o <output_dir> -r`

4. **Verify results:**
   - Check the command exit code (`0`) and processed count in stdout.
   - Visually inspect a crop around the watermark location in the output image(s) to confirm no residual mark or distortion remains.
