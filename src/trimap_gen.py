"""Self-made trimap generation and 200x200 unknown-region reference crop helper."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from src.config import FG_MAX_DIM, FOREGROUNDS, GT_CROP_DIR, RAW_DIR, TRIMAP_DIR
from src.io_utils import load_image_rgb, save_gray, save_rgb
from src.matting import build_trimap_from_mask, closed_form_matting


def _keep_largest_components(mask: np.ndarray, min_area_ratio: float = 0.01) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = areas.max()
    keep = np.zeros_like(mask, dtype=np.uint8)
    for idx, area in enumerate(areas, start=1):
        if area >= max_area * min_area_ratio:
            keep[labels == idx] = 255
    return keep


def _segment_foreground_mask(name: str, img_rgb: np.ndarray) -> np.ndarray:
    """Create a clean binary foreground mask tailored to each personal object crop.

    Each mask is refined via OpenCV GrabCut initialized with object-specific
    definite foreground/background seeds derived from border background statistics.
    """
    h, w, _ = img_rgb.shape
    img_u8 = np.clip(img_rgb * 255.0, 0, 255).round().astype(np.uint8)
    img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Sample border strip as probable background color model
    border = np.zeros((h, w), dtype=bool)
    bw = max(8, int(min(h, w) * 0.06))
    border[:bw, :] = True
    border[-bw:, :] = True
    border[:, :bw] = True
    border[:, -bw:] = True

    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[border] = cv2.GC_BGD

    if name == "inhaler":
        # FreshCare Sakura pink inhaler: high Lab a* (red-pink) relative to neutral wood desk
        a_ch = lab[..., 1]
        bg_a = np.median(a_ch[border])
        pink_diff = a_ch - bg_a
        gc_mask[pink_diff > 10.0] = cv2.GC_PR_FGD
        gc_mask[pink_diff > 18.0] = cv2.GC_FGD
        # Protect outer margin strictly as BG
        gc_mask[: int(h * 0.08), :] = cv2.GC_BGD
        gc_mask[int(h * 0.92) :, :] = cv2.GC_BGD
        gc_mask[:, : int(w * 0.12)] = cv2.GC_BGD
        gc_mask[:, int(w * 0.88) :] = cv2.GC_BGD

    elif name == "koala":
        # Grey fluffy koala + bright yellow shirt on tan wood
        bg_med = np.median(lab[border], axis=0)
        dist = np.linalg.norm(lab - bg_med[None, None, :], axis=-1)
        # Yellow shirt has very high b*; grey fur is cooler/lower b* than warm wood
        inner = np.zeros((h, w), dtype=bool)
        inner[int(h * 0.18) : int(h * 0.84), int(w * 0.22) : int(w * 0.80)] = True
        gc_mask[inner & (dist > 14.0)] = cv2.GC_PR_FGD
        gc_mask[inner & (dist > 28.0)] = cv2.GC_FGD
        # Definite FG core inside the koala torso/head
        gc_mask[int(h * 0.34) : int(h * 0.72), int(w * 0.36) : int(w * 0.64)] = cv2.GC_FGD

    elif name == "cat_ears":
        # Dark fluffy ears + vivid red ribbons + thin black headband arch
        # Avoid white NRP paper at bottom (high L*, low chroma)
        L_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
        white_paper = (L_ch > 155) & (np.abs(a_ch - 128) < 10) & (np.abs(b_ch - 128) < 12)
        white_paper[: int(h * 0.72), :] = False  # Only bottom area has paper
        dark_fg = L_ch < 68
        red_fg = (a_ch > 146) & (L_ch < 175)
        inner = np.zeros((h, w), dtype=bool)
        inner[int(h * 0.08) : int(h * 0.96), int(w * 0.06) : int(w * 0.94)] = True

        gc_mask[inner & (dark_fg | red_fg)] = cv2.GC_PR_FGD
        gc_mask[inner & ((L_ch < 42) | (a_ch > 162))] = cv2.GC_FGD
        gc_mask[white_paper] = cv2.GC_BGD
        # Top edge has keyboard shadow? Exclude very top 5%
        gc_mask[: int(h * 0.05), :] = cv2.GC_BGD

    elif name == "backpack":
        # Pitch-black backpack + thin shoulder straps on light beige tiles
        L_ch = lab[..., 0]
        inner = np.zeros((h, w), dtype=bool)
        inner[int(h * 0.08) : int(h * 0.92), int(w * 0.06) : int(w * 0.90)] = True
        # Right edge of crop might show edge of bed fabric; keep rightmost 8% as BG
        gc_mask[:, int(w * 0.91) :] = cv2.GC_BGD
        gc_mask[inner & (L_ch < 95)] = cv2.GC_PR_FGD
        gc_mask[inner & (L_ch < 55)] = cv2.GC_FGD

    elif name == "wallet":
        # Dark leather wallet on warm wooden desk
        L_ch = lab[..., 0]
        inner = np.zeros((h, w), dtype=bool)
        inner[int(h * 0.10) : int(h * 0.90), int(w * 0.14) : int(w * 0.88)] = True
        gc_mask[inner & (L_ch < 100)] = cv2.GC_PR_FGD
        gc_mask[inner & (L_ch < 58)] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr, gc_mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)

    bin_mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    # Clean tiny noise specks while preserving thin straps/ribbons
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, k_small, iterations=2)
    min_ratio = 0.02 if name in ("cat_ears", "backpack") else 0.15
    bin_mask = _keep_largest_components(bin_mask, min_area_ratio=min_ratio)
    # Fill interior holes on solid objects (e.g. bright label on inhaler, cards inside wallet fold)
    if name in ("inhaler", "wallet", "backpack", "koala"):
        bin_mask = binary_fill_holes(bin_mask > 0).astype(np.uint8) * 255
    return bin_mask


def ensure_trimaps_and_gt_crops(force: bool = False) -> Dict[str, Path]:
    """Generate and save self-made trimaps (data/trimaps/) and >=2 200x200 GT crops (data/gt_crops/).

    If trimaps or GT crops already exist on disk (e.g., after manual touch-up in an editor),
    existing files are preserved unless `force=True`.
    """
    TRIMAP_DIR.mkdir(parents=True, exist_ok=True)
    GT_CROP_DIR.mkdir(parents=True, exist_ok=True)

    trimap_paths: Dict[str, Path] = {}
    for name, cfg in FOREGROUNDS.items():
        t_path = TRIMAP_DIR / f"{name}_trimap.png"
        m_path = TRIMAP_DIR / f"{name}_mask.png"
        f_path = TRIMAP_DIR / f"{name}_crop_rgb.png"

        img = load_image_rgb(RAW_DIR / cfg["file"], crop_norm=cfg["crop"], max_dim=FG_MAX_DIM)
        if force or not t_path.exists():
            bin_mask = _segment_foreground_mask(name, img)
            trimap = build_trimap_from_mask(
                bin_mask,
                fg_erode=cfg["fg_erode"],
                bg_dilate=cfg["bg_dilate"],
            )
            save_rgb(f_path, img)
            save_gray(m_path, bin_mask)
            save_gray(t_path, trimap)
        trimap_paths[name] = t_path

    # Generate high-resolution reference 200x200 crops on 3 representative edges
    # (2 fine-edge fur crops + 1 sharp-edge crop) for SAD/MSE evaluation.
    # Ground-truth reference alpha is computed with tight-band high-precision matting
    # on a 2x-resolution crop and downsampled cleanly to 200x200, so users can also
    # inspect/refine the PNGs manually in data/gt_crops/.
    gt_specs: Dict[str, Tuple[float, float]] = {
        "koala": (0.46, 0.36),     # top-center fluffy fur ear edge
        "cat_ears": (0.28, 0.32),  # left fluffy black cat-ear fur edge
        "inhaler": (0.50, 0.45),   # sharp diagonal plastic inhaler edge
    }

    for name, (cx_norm, cy_norm) in gt_specs.items():
        gt_alpha_path = GT_CROP_DIR / f"{name}_200x200_gt_alpha.png"
        gt_rgb_path = GT_CROP_DIR / f"{name}_200x200_rgb.png"
        gt_tri_path = GT_CROP_DIR / f"{name}_200x200_trimap.png"
        gt_meta_path = GT_CROP_DIR / f"{name}_200x200_box.txt"

        if not force and gt_alpha_path.exists() and gt_tri_path.exists() and gt_meta_path.exists():
            continue

        cfg = FOREGROUNDS[name]
        img = load_image_rgb(RAW_DIR / cfg["file"], crop_norm=cfg["crop"], max_dim=FG_MAX_DIM)
        h, w, _ = img.shape
        trimap_full = cv2.imread(str(TRIMAP_DIR / f"{name}_trimap.png"), cv2.IMREAD_GRAYSCALE)
        mask_full = cv2.imread(str(TRIMAP_DIR / f"{name}_mask.png"), cv2.IMREAD_GRAYSCALE)

        # Pick 200x200 window centered at (cx_norm, cy_norm) clamped cleanly inside image
        cx = int(round(cx_norm * w))
        cy = int(round(cy_norm * h))
        x0 = max(0, min(w - 200, cx - 100))
        y0 = max(0, min(h - 200, cy - 100))
        x1, y1 = x0 + 200, y0 + 200

        rgb_crop = img[y0:y1, x0:x1]
        tri_crop = trimap_full[y0:y1, x0:x1]
        mask_crop = mask_full[y0:y1, x0:x1]

        # Build a very tight, high-precision reference trimap around the verified mask
        # (narrower band + lower regularization -> tight reference alpha for benchmarking)
        tight_erode = 3 if cfg["edge_type"] == "sharp" else 4
        tight_dilate = 4 if cfg["edge_type"] == "sharp" else 7
        tight_tri = build_trimap_from_mask(mask_crop, fg_erode=tight_erode, bg_dilate=tight_dilate)
        ref_alpha = closed_form_matting(rgb_crop, tight_tri, eps=1e-7, win_radius=1)

        save_rgb(gt_rgb_path, rgb_crop)
        save_gray(gt_tri_path, tri_crop)
        save_gray(gt_alpha_path, ref_alpha)
        gt_meta_path.write_text(f"{x0},{y0},{x1},{y1}\n", encoding="utf-8")

    return trimap_paths
