"""FastAPI server exposing POST /clean for deterministic Gemini sparkle removal."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

from .core import DEFAULT_ASSETS_DIR, remove_sparkle

app = FastAPI(
    title="Deterministic Gemini Sparkle Watermark Remover API",
    version="0.1.0",
    description="Zero-ML exact inverse alpha compositing API for Gemini bottom-right watermarks.",
)


def get_assets_dir() -> Path:
    return Path(os.environ.get("GEMINI_ASSETS_DIR", str(DEFAULT_ASSETS_DIR)))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/clean")
async def clean_endpoint(
    file: UploadFile = File(...),
    preset: str | None = Query(default=None, pattern="^(small|large|auto)$"),
    align_search: int = Query(default=3, ge=0, le=10),
    dering: bool = Query(default=True),
    assets_dir: Path = Depends(get_assets_dir),
) -> Response:
    """Accept an uploaded image and return lossless PNG bytes with the sparkle removed."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise HTTPException(status_code=400, detail="Failed to decode uploaded image.")

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] not in (3, 4):
        raise HTTPException(status_code=400, detail=f"Unsupported channel count: {image.shape[2]}")

    try:
        cleaned = remove_sparkle(
            image,
            preset=preset,
            assets_dir=assets_dir,
            align_search=align_search,
            dering=dering,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    ok, encoded = cv2.imencode(".png", cleaned)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode output PNG.")

    return Response(content=encoded.tobytes(), media_type="image/png")
