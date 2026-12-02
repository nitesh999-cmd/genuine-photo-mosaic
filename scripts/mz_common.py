"""Shared paths and image helpers for the mosaic scripts (local processing only)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from PIL import Image, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()
Image.MAX_IMAGE_PIXELS = 250_000_000

# Working folder for photos and outputs. Keep it OUTSIDE this repository so photos are never committed.
ROOT = Path(os.environ.get("MOSAIC_ROOT") or Path.home() / "PhotoMosaic")
RAW = ROOT / "raw"
WORK = ROOT / "work"
PROXY = WORK / "proxy"
SHEETS = ROOT / "sheets"
OUT = ROOT / "out"
MODELS = ROOT / "models"
YUNET = MODELS / "face_detection_yunet_2023mar.onnx"

INDEX_JSON = WORK / "index.json"
CATALOG_JSON = WORK / "catalog.json"

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".3gp", ".avi", ".mkv", ".webm", ".mpg", ".mts"}

PROXY_LONG_EDGE = 1600
PROXY_QUALITY = 90


def open_upright(path: Path) -> Image.Image:
    """Open an image, apply EXIF orientation, return RGB (pixels untouched otherwise)."""
    with Image.open(path) as im:
        im.load()
        upright = ImageOps.exif_transpose(im)
        return upright.convert("RGB")


def fit_long_edge(im: Image.Image, long_edge: int) -> Image.Image:
    """Downscale so the long edge is at most `long_edge` (never upscales)."""
    w, h = im.size
    scale = long_edge / max(w, h)
    if scale >= 1:
        return im.copy()
    return im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)
