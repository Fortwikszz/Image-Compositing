"""Image I/O, EXIF inspection, and deterministic preprocessing utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import ExifTags, Image, ImageOps


def load_image_rgb(
    path: str | Path,
    crop_norm: Optional[Tuple[float, float, float, float]] = None,
    max_dim: Optional[int] = None,
) -> np.ndarray:
    """Load an image as float32 RGB in [0, 1] with EXIF orientation applied.

    Args:
        path: Path to image file.
        crop_norm: Optional normalized crop box (x0, y0, x1, y1) in [0, 1].
        max_dim: Optional maximum side length (preserves aspect ratio).

    Returns:
        np.ndarray of shape (H, W, 3), dtype float32, values in [0, 1].
    """
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if crop_norm is not None:
            w, h = im.size
            x0, y0, x1, y1 = crop_norm
            box = (
                int(round(x0 * w)),
                int(round(y0 * h)),
                int(round(x1 * w)),
                int(round(y1 * h)),
            )
            im = im.crop(box)
        if max_dim is not None and max(im.size) > max_dim:
            scale = max_dim / float(max(im.size))
            new_size = (int(round(im.size[0] * scale)), int(round(im.size[1] * scale)))
            im = im.resize(new_size, Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0


def load_gray_u8(path: str | Path, target_hw: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Load a single-channel uint8 mask/trimap (nearest-neighbor resize if needed)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L")
        if target_hw is not None:
            th, tw = target_hw
            if im.size != (tw, th):
                im = im.resize((tw, th), Image.Resampling.NEAREST)
        return np.asarray(im, dtype=np.uint8)


def save_rgb(path: str | Path, img_float: np.ndarray) -> None:
    """Save a float [0, 1] or uint8 RGB array to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if img_float.dtype != np.uint8:
        arr = np.clip(img_float * 255.0, 0, 255).round().astype(np.uint8)
    else:
        arr = img_float
    Image.fromarray(arr, mode="RGB").save(path)


def save_gray(path: str | Path, gray: np.ndarray) -> None:
    """Save a float [0, 1] or uint8 2D array to disk as grayscale PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if gray.dtype != np.uint8:
        arr = np.clip(gray * 255.0, 0, 255).round().astype(np.uint8)
    else:
        arr = gray
    Image.fromarray(arr, mode="L").save(path)


def inspect_raw_exif(raw_dir: str | Path) -> List[Dict[str, object]]:
    """Verify EXIF metadata across all raw photos in data/raw/."""
    raw_dir = Path(raw_dir)
    records: List[Dict[str, object]] = []
    for p in sorted(raw_dir.glob("*.jpg")):
        with Image.open(p) as im:
            exif = im.getexif()
            tags = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
            records.append(
                {
                    "filename": p.name,
                    "width": im.size[0],
                    "height": im.size[1],
                    "exif_tag_count": len(exif),
                    "make": str(tags.get("Make", "MISSING")),
                    "model": str(tags.get("Model", "MISSING")),
                    "datetime": str(tags.get("DateTimeOriginal", tags.get("DateTime", "MISSING"))),
                    "orientation": int(tags.get("Orientation", 1)),
                    "size_mb": round(os.path.getsize(p) / (1024 * 1024), 2),
                }
            )
    return records
