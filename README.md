# Watermark Remover CLI & Agent Skill

A lightweight, fast CLI, batch watermark remover, and coding-agent skill built with Python, NumPy, and Pillow — no heavy AI model downloads required.

## Install as an Agent Skill

Install directly from GitHub for **Antigravity** or **Claude Code**:

```bash
# Antigravity (global across all workspaces)
git clone git@github.com:unb-hariomVashista/watermark-remover.git ~/.gemini/config/skills/watermark-remover

# Claude Code (global across all projects)
git clone git@github.com:unb-hariomVashista/watermark-remover.git ~/.claude/skills/watermark-remover

# Or via Skills CLI (installs from .agents/skills/watermark-remover)
npx skills add unb-hariomVashista/watermark-remover
```

*(Ensure `numpy` and `pillow` are installed on the machine: `pip install numpy pillow`.)*

Once installed, ask your agent naturally—for example:
> "Remove the watermarks from the images in the `photos/` folder."

## Setup

Requires **Python 3.10+** with `numpy` and `pillow`:

```bash
# Install dependencies (if not already installed)
pip install numpy pillow

# Optional: enable AI inpainting for complex/intricate patterns (LaMa)
pip install simple-lama-inpainting

# Optional: install as a global CLI command (`remove-watermark`)
pip install -e .
```

You can also run it directly without installing:

```bash
python3 remove_watermark.py --help
```

## How to Run

### Easiest way (no flags needed)

By default, the tool automatically targets and removes watermarks in the **bottom-right corner** (`18%×15%` area):

```bash
# Clean a folder of images (saves to photos/cleaned/)
python3 remove_watermark.py photos

# Clean a single image (saves to photo_clean.png)
python3 remove_watermark.py photo.png
```

### 1. Preview the mask first (optional)

Before modifying a batch, check what region/watermark is being targeted using `--dry-run --save-masks`:

```bash
python3 remove_watermark.py photos --corner bottom-right --corner-size 15%x15% --auto --dry-run --save-masks ./debug_masks
```

### 2. Remove watermarks from a folder (batch mode)

By default, cleaned images are saved to `<input_folder>/cleaned/` (or specify `-o <output_dir>`):

```bash
# Fixed corner watermark (e.g. bottom-right logo or timestamp)
python3 remove_watermark.py photos -o cleaned --corner bottom-right --corner-size 20%x12%

# Fixed pixel region (x,y,width,height) on textured/striped backgrounds
python3 remove_watermark.py photos --region 878,878,48,48 --dilate 1 --mode patch --patch-size 11

# Auto-detect a static watermark shared across a batch of varied photos
python3 remove_watermark.py photos -o cleaned --auto-batch

# Recurse into subfolders
python3 remove_watermark.py photos -o cleaned -r --corner bottom-right
```

### 3. Remove a watermark from a single image

By default, a single file is saved next to the original as `<name>_clean.<ext>`:

```bash
# Using a custom mask image (white = watermark area to remove)
python3 remove_watermark.py photo.png --mask wm_mask.png --mode alpha

# Using a fixed region
python3 remove_watermark.py photo.jpg -o photo_clean.jpg --region 80%,85%,18%,12%
```

## Choosing the Right Mode (`--mode`)

- `auto` *(default)*: Automatically detects a **Gemini 4-pointed sparkle watermark** in the bottom-right corner and removes it with **Reverse Alpha Blending** (zero blur, preserves stripes/patterns, no extra downloads). For other watermark types, it uses `ai` if `simple-lama-inpainting` is installed, else `harmonic`.
- `gemini`: Forces Gemini sparkle detection + Reverse Alpha Blending.
- `ai`: Forces LaMa AI inpainting (for large/opaque watermarks over complex scenes). Requires `pip install simple-lama-inpainting`.
- `harmonic`: Fast multi-scale diffusion with subtle grain matching. Best for **smooth backgrounds** (skies, walls, gradients).
- `patch`: Structure-guided texture synthesis. Best for **repeating/textured backgrounds** (stripes, wood, grass).
- `alpha`: Inverse alpha-matting. Best for **semi-transparent watermarks** when paired with a tight `--mask`.

## CLI Options Reference

| Option | Description |
| --- | --- |
| `input` | Input image file or directory of images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`) |
| `-o`, `--output` | Output file or directory (default: `<file>_clean.<ext>` or `<dir>/cleaned/`) |
| `--mask PATH` | Binary/alpha mask image (white = remove) |
| `--region X,Y,W,H` | Bounding box in pixels or percentages (e.g. `80%,85%,18%,12%`) |
| `--corner NAME` | `top-left`, `top-right`, `bottom-left`, `bottom-right`, or `center` |
| `--corner-size WxH` | Box size for `--corner` (default: `20%x12%`) |
| `--corner-margin M` | Edge margin for `--corner` (default: `2%`) |
| `--auto` | Auto-detect watermark per image (combine with `--corner` or `--region` to restrict search) |
| `--auto-batch` | Auto-detect a static watermark shared across a batch of images |
| `--sensitivity 0.0..1.0` | Auto-detection sensitivity (default: `0.5`) |
| `--dilate N` | Expand mask outward by `N` pixels (default: `2`) |
| `--mode {harmonic,patch,alpha}` | Removal algorithm (default: `harmonic`) |
| `--iterations N` | Diffusion iterations for `harmonic` mode (default: `35`) |
| `--patch-size N` | Patch size for `patch` mode (default: `7`) |
| `--alpha FLOAT` | Fixed opacity `0.05..0.90` for `alpha` mode (auto-estimated if omitted) |
| `--watermark-color R,G,B` | Watermark RGB color for `alpha` mode (auto-estimated if omitted) |
| `-r`, `--recursive` | Process subdirectories recursively |
| `--quality N` | JPEG/WebP output quality (default: `95`) |
| `--save-masks DIR` | Save generated masks for inspection |
| `--dry-run` | Run detection without writing cleaned images |
| `-q`, `--quiet` | Suppress progress output |

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
