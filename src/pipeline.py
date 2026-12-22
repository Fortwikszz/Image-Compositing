"""End-to-end Track M experimental pipeline, visualizations, ablations, and live demo."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.blending import alpha_feather_blend, place_foreground_on_canvas, poisson_normal_clone
from src.config import (
    BACKGROUNDS,
    BG_MAX_DIM,
    FG_MAX_DIM,
    FOREGROUNDS,
    GT_CROP_DIR,
    OUT_DIR,
    PAIRS,
    RAW_DIR,
    SEED,
    TRIMAP_DIR,
)
from src.harmonization import compute_lab_stats, harmonize_lab
from src.io_utils import inspect_raw_exif, load_gray_u8, load_image_rgb, save_gray, save_rgb
from src.matting import build_trimap_from_mask, closed_form_matting, decontaminate_foreground, solve_matte_multiscale_safe
from src.metrics import compute_composite_metrics, compute_matte_metrics
from src.trimap_gen import ensure_trimaps_and_gt_crops


def set_deterministic_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def align_empty_desk_to_gt(bg_empty: np.ndarray, gt_real: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Align empty ITS desk (114120) to real GT photo (114113) via ECC homography/affine.

    Masks out the center desk region (where the real inhaler sits in 114113) so alignment
    relies purely on the static desk edges, power strip, and top background.
    """
    h, w, _ = gt_real.shape
    bg_u8 = cv2.cvtColor(np.clip(bg_empty * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gt_u8 = cv2.cvtColor(np.clip(gt_real * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

    # Mask out center area where the inhaler sits so ECC locks strictly onto static landmarks
    static_mask = np.full((h, w), 255, dtype=np.uint8)
    static_mask[int(h * 0.38) : int(h * 0.88), int(w * 0.30) : int(w * 0.70)] = 0

    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-6)
    try:
        _, warp = cv2.findTransformECC(
            gt_u8,
            bg_u8,
            warp,
            cv2.MOTION_AFFINE,
            criteria,
            inputMask=static_mask,
        )
        aligned = cv2.warpAffine(
            bg_empty,
            warp,
            (w, h),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return np.clip(aligned, 0.0, 1.0).astype(np.float32), warp
    except cv2.error:
        return bg_empty.copy(), warp


def estimate_gt_inhaler_pose(
    aligned_empty: np.ndarray,
    gt_real: np.ndarray,
    fg_alpha: np.ndarray,
) -> Tuple[Tuple[float, float], float, float, Tuple[int, int, int, int]]:
    """Measure the exact center, width-scale, and angle of the real inhaler in 114113."""
    h, w, _ = gt_real.shape
    # Detect full inhaler (pink ends + white center label) via RGB diff against aligned empty desk
    diff = np.linalg.norm(gt_real - aligned_empty, axis=-1)
    gt_lab = cv2.cvtColor(np.clip(gt_real * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(np.clip(aligned_empty * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    a_diff = gt_lab[..., 1] - bg_lab[..., 1]

    roi = np.zeros((h, w), dtype=bool)
    roi[int(h * 0.42) : int(h * 0.88), int(w * 0.34) : int(w * 0.66)] = True
    # Pink ends OR bright white label (both have noticeable RGB difference from wood grain)
    cand = (roi & ((a_diff > 8.0) | (diff > 0.14))).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, k, iterations=3)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)

    # Keep only the largest connected component (the inhaler itself, excluding shadows)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    if num_l > 1:
        best_l = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cand = (labels == best_l).astype(np.uint8) * 255

    ys, xs = np.where(cand > 0)
    if len(ys) < 50:
        return (0.482, 0.642), 0.175, 4.0, (int(w * 0.35), int(h * 0.45), int(w * 0.62), int(h * 0.85))

    def _major_axis_angle(mask_bool: np.ndarray) -> Tuple[float, float]:
        my, mx = np.where(mask_bool)
        pts = np.stack([mx - mx.mean(), my - my.mean()], axis=1).astype(np.float64)
        cov = np.cov(pts, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)
        v = eigvecs[:, np.argmax(eigvals)]
        if v[1] < 0:
            v = -v
        angle_deg = float(np.rad2deg(np.arctan2(v[1], v[0])))
        major_len = float(np.sqrt(max(eigvals)))
        return angle_deg, major_len

    gt_ang, gt_len = _major_axis_angle(cand > 0)
    fg_ang, fg_len = _major_axis_angle(fg_alpha > 0.5)
    angle_delta = fg_ang - gt_ang

    cx = float(xs.mean()) / float(w)
    cy = float(ys.mean()) / float(h)

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    gt_box_w = x1 - x0

    # Match physical major-axis length exactly by projecting rotated FG tight box width
    ys_f, xs_f = np.where(fg_alpha > 0.5)
    fh, fw = fg_alpha.shape
    pad_f = 8
    tw = min(fw, int(xs_f.max()) + pad_f + 1) - max(0, int(xs_f.min()) - pad_f)
    th = min(fh, int(ys_f.max()) + pad_f + 1) - max(0, int(ys_f.min()) - pad_f)
    rad = np.deg2rad(abs(angle_delta))
    rot_w = tw * abs(np.cos(rad)) + th * abs(np.sin(rad))
    pixel_scale = gt_len / max(fg_len, 1e-6)
    scale = float(rot_w * pixel_scale) / float(w)

    pad = 45
    roi_box = (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
    return (cx, cy), scale, angle_delta, roi_box


def _draw_zoom_box(img: np.ndarray, box_px: Tuple[int, int, int, int], color=(1.0, 0.85, 0.2)) -> np.ndarray:
    out = img.copy()
    x0, y0, x1, y1 = box_px
    out_u8 = np.clip(out * 255, 0, 255).astype(np.uint8)
    col_u8 = tuple(int(c * 255) for c in color)
    cv2.rectangle(out_u8, (x0, y0), (x1, y1), col_u8, 3)
    return out_u8.astype(np.float32) / 255.0


def save_pair_comparison_grid(
    pair_id: str,
    fg_rgb: np.ndarray,
    trimap: np.ndarray,
    alpha: np.ndarray,
    bg_rgb: np.ndarray,
    results: Dict[str, np.ndarray],
    zoom_box_norm: Tuple[float, float, float, float],
    out_path: Path,
    gt_real: Optional[np.ndarray] = None,
) -> None:
    """Save 2-row publication-ready qualitative comparison grid (full images + critical zoom crops)."""
    bh, bw, _ = bg_rgb.shape
    zx0 = int(round(zoom_box_norm[0] * bw))
    zy0 = int(round(zoom_box_norm[1] * bh))
    zx1 = int(round(zoom_box_norm[2] * bw))
    zy1 = int(round(zoom_box_norm[3] * bh))
    zbox = (zx0, zy0, zx1, zy1)

    panels: List[Tuple[str, np.ndarray, Optional[np.ndarray]]] = [
        ("Background", bg_rgb, bg_rgb[zy0:zy1, zx0:zx1]),
        ("Alpha Feather\n(Raw)", results["alpha_raw"], results["alpha_raw"][zy0:zy1, zx0:zx1]),
        ("Alpha Feather\n+ Lab Harm.", results["alpha_harm"], results["alpha_harm"][zy0:zy1, zx0:zx1]),
        ("Poisson NORMAL\n(Raw)", results["poisson_raw"], results["poisson_raw"][zy0:zy1, zx0:zx1]),
        ("Poisson NORMAL\n+ Lab Harm.", results["poisson_harm"], results["poisson_harm"][zy0:zy1, zx0:zx1]),
    ]
    if gt_real is not None:
        panels.append(("Real GT Photo\n(114113)", gt_real, gt_real[zy0:zy1, zx0:zx1]))

    ncols = len(panels)
    fig, axes = plt.subplots(2, ncols, figsize=(3.3 * ncols, 6.8), dpi=150)
    for col, (title, full_im, zoom_im) in enumerate(panels):
        axes[0, col].imshow(_draw_zoom_box(full_im, zbox))
        axes[0, col].set_title(title, fontsize=10, fontweight="bold")
        axes[0, col].axis("off")

        axes[1, col].imshow(zoom_im)
        axes[1, col].set_title("Zoom (Critical Edge)", fontsize=9, color="#444444")
        axes[1, col].axis("off")

    fig.suptitle(f"Qualitative Comparison — {pair_id}", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout(h_pad=1.6, w_pad=0.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_matting_overview(
    matting_cache: Dict[str, Dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    """Save 5-row overview: Foreground crop | Self-made Trimap | Closed-Form Alpha Matte | Checkerboard Cutout."""
    names = list(matting_cache.keys())
    fig, axes = plt.subplots(len(names), 4, figsize=(13, 3.0 * len(names)), dpi=140)
    col_titles = ["Foreground Crop", "Self-Made Trimap", "Closed-Form Alpha", "Cutout (Checkerboard)"]

    for r, name in enumerate(names):
        item = matting_cache[name]
        img = item["fg_rgb"]
        tri = item["trimap"]
        alpha = item["alpha"]
        fg_clean = item["fg_clean"]

        # Build checkerboard background to inspect semi-transparent edges cleanly
        h, w = alpha.shape
        yy, xx = np.indices((h, w))
        chk = (((yy // 16) + (xx // 16)) % 2).astype(np.float32)
        chk_rgb = np.stack([0.78 + 0.16 * chk] * 3, axis=-1)
        cutout = alpha[..., None] * fg_clean + (1.0 - alpha[..., None]) * chk_rgb

        row_imgs = [img, tri, alpha, cutout]
        for c, im in enumerate(row_imgs):
            ax = axes[r, c]
            if im.ndim == 2:
                ax.imshow(im, cmap="gray", vmin=0, vmax=(255 if im.dtype == np.uint8 else 1.0))
            else:
                ax.imshow(np.clip(im, 0, 1))
            if r == 0:
                ax.set_title(col_titles[c], fontsize=11, fontweight="bold")
            if c == 0:
                ax.set_ylabel(name, fontsize=11, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Closed-Form Matting Results (All 5 Personal Objects)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_ablation_studies(
    matting_cache: Dict[str, Dict[str, np.ndarray]],
    pair1_data: Dict[str, object],
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run >=4-value ablation studies on:
      1) Closed-form matting epsilon (SAD & MSE on 200x200 unknown crops)
      2) Alpha feathering radius (PSNR, SSIM, LPIPS on Pair 1 GT)
      3) Lab harmonization strength (PSNR, SSIM, LPIPS, Lab delta_E on Pair 1 GT)
    """
    ab_dir = out_dir / "ablation"
    ab_dir.mkdir(parents=True, exist_ok=True)

    # --- Ablation 1: Closed-form epsilon across 5 log-spaced values ---
    eps_values = [1e-8, 1e-6, 1e-4, 1e-2, 1e-1]
    crop_names = ["koala", "cat_ears", "inhaler"]
    eps_rows = []
    koala_strip = []

    for eps in eps_values:
        sads, mses = [], []
        for cname in crop_names:
            rgb_c = load_image_rgb(GT_CROP_DIR / f"{cname}_200x200_rgb.png")
            tri_c = load_gray_u8(GT_CROP_DIR / f"{cname}_200x200_trimap.png")
            gt_c = load_gray_u8(GT_CROP_DIR / f"{cname}_200x200_gt_alpha.png").astype(np.float32) / 255.0
            pred = closed_form_matting(rgb_c, tri_c, eps=eps, win_radius=1)
            m = compute_matte_metrics(pred, gt_c, tri_c)
            sads.append(m["SAD"])
            mses.append(m["MSE"])
            if cname == "koala":
                koala_strip.append((f"eps={eps:.0e}\nMSE={m['MSE']:.4f}", pred))
        eps_rows.append(
            {
                "epsilon": eps,
                "mean_SAD": float(np.mean(sads)),
                "mean_MSE": float(np.mean(mses)),
                "koala_SAD": float(sads[0]),
                "cat_ears_SAD": float(sads[1]),
                "inhaler_SAD": float(sads[2]),
            }
        )
    df_eps = pd.DataFrame(eps_rows)
    df_eps.to_csv(ab_dir / "ablation_epsilon.csv", index=False)

    # Plot Ablation 1 (metric curves + koala edge matte visual strip)
    fig = plt.figure(figsize=(12, 6.2), dpi=150)
    gs = fig.add_gridspec(2, 5, height_ratios=[1.2, 1.0])
    ax1 = fig.add_subplot(gs[0, :3])
    ax2 = fig.add_subplot(gs[0, 3:])

    x_labels = [f"{v:.0e}" for v in eps_values]
    ax1.plot(x_labels, df_eps["koala_SAD"], marker="o", label="koala (fur)")
    ax1.plot(x_labels, df_eps["cat_ears_SAD"], marker="s", label="cat_ears (fur)")
    ax1.plot(x_labels, df_eps["inhaler_SAD"], marker="^", label="inhaler (sharp)")
    ax1.set_title("Ablation: Closed-Form Regularization ε vs. Unknown-Region SAD")
    ax1.set_xlabel("Regularization ε")
    ax1.set_ylabel("SAD (lower is better)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(x_labels, df_eps["mean_MSE"], marker="o", color="#d63384", linewidth=2)
    ax2.set_title("Mean Unknown-Region MSE vs. ε")
    ax2.set_xlabel("Regularization ε")
    ax2.set_ylabel("Mean MSE (lower is better)")
    ax2.grid(True, alpha=0.3)

    for i, (lbl, matte_im) in enumerate(koala_strip):
        axv = fig.add_subplot(gs[1, i])
        axv.imshow(matte_im, cmap="gray", vmin=0, vmax=1)
        axv.set_title(lbl, fontsize=9)
        axv.axis("off")

    plt.tight_layout()
    plt.savefig(ab_dir / "ablation_epsilon_plot.png", bbox_inches="tight")
    plt.close(fig)

    # --- Ablation 2: Feathering radius across 5 values on Pair 1 GT ---
    fg_harm = pair1_data["fg_harm"]
    bg_aligned = pair1_data["bg_aligned"]
    alpha_canvas = pair1_data["alpha_canvas"]
    gt_real = pair1_data["gt_real"]
    roi_box = pair1_data["roi_box"]

    feather_values = [0, 2, 5, 10, 20]
    f_rows = []
    for r in feather_values:
        comp = alpha_feather_blend(fg_harm, bg_aligned, alpha_canvas, feather_radius=r)
        m = compute_composite_metrics(comp, gt_real, roi_box=roi_box)
        f_rows.append({"feather_radius": r, **m})
    df_feather = pd.DataFrame(f_rows)
    df_feather.to_csv(ab_dir / "ablation_feather.csv", index=False)

    # --- Ablation 3: Lab Harmonization strength across 5 values on Pair 1 GT ---
    fg_raw = pair1_data["fg_raw"]
    strength_values = [0.0, 0.25, 0.50, 0.75, 1.0]
    s_rows = []
    for s in strength_values:
        fg_s = harmonize_lab(fg_raw, bg_aligned, alpha_canvas, strength=s)
        comp = alpha_feather_blend(fg_s, bg_aligned, alpha_canvas, feather_radius=3)
        m = compute_composite_metrics(comp, gt_real, roi_box=roi_box)
        lstats = compute_lab_stats(fg_s, bg_aligned, alpha_canvas)
        s_rows.append(
            {
                "harm_strength": s,
                "delta_E_mean": lstats["delta_E_mean"],
                **m,
            }
        )
    df_strength = pd.DataFrame(s_rows)
    df_strength.to_csv(ab_dir / "ablation_harmonization_strength.csv", index=False)

    # Combined compositing ablation plot (feather radius + harmonization strength)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=150)

    axes[0].plot(df_feather["feather_radius"], df_feather["PSNR_roi"], marker="o", label="PSNR (ROI, dB)")
    axes[0].set_xlabel("Feathering Radius (px)")
    axes[0].set_ylabel("PSNR (dB, higher better)", color="#1f77b4")
    axes[0].set_title("Ablation: Feathering Radius on GT Pair")
    axes[0].grid(True, alpha=0.3)
    ax0_r = axes[0].twinx()
    ax0_r.plot(df_feather["feather_radius"], df_feather["LPIPS_roi"], marker="s", color="#e63946", label="LPIPS (ROI)")
    ax0_r.set_ylabel("LPIPS (lower better)", color="#e63946")

    axes[1].plot(df_strength["harm_strength"], df_strength["PSNR_roi"], marker="o", label="PSNR (ROI, dB)")
    axes[1].set_xlabel("Lab Harmonization Strength")
    axes[1].set_ylabel("PSNR (dB, higher better)", color="#1f77b4")
    axes[1].set_title("Ablation: Lab Harmonization Strength on GT Pair")
    axes[1].grid(True, alpha=0.3)
    ax1_r = axes[1].twinx()
    ax1_r.plot(df_strength["harm_strength"], df_strength["delta_E_mean"], marker="^", color="#2a9d8f", label="Lab ΔE (FG vs BG)")
    ax1_r.set_ylabel("Lab Mean ΔE (lower = closer to BG)", color="#2a9d8f")

    plt.tight_layout()
    plt.savefig(ab_dir / "ablation_compositing_plot.png", bbox_inches="tight")
    plt.close(fig)

    return df_eps, df_feather, df_strength


def build_blind_user_study(
    pair_outputs: Dict[str, Dict[str, np.ndarray]],
    out_dir: Path,
    seed: int = SEED,
) -> Path:
    """Create mobile-friendly 2x2 randomized blind A/B/C/D sheets + per-option PNGs for Google Forms."""
    rng = random.Random(seed)
    study_dir = out_dir / "user_study"
    indiv_dir = study_dir / "per_option"
    study_dir.mkdir(parents=True, exist_ok=True)
    indiv_dir.mkdir(parents=True, exist_ok=True)

    method_keys = ["alpha_raw", "alpha_harm", "poisson_raw", "poisson_harm"]
    labels = ["A", "B", "C", "D"]
    answer_key: Dict[str, Dict[str, str]] = {}

    pair_meta = {p["id"]: p for p in PAIRS}

    for q_idx, (pid, res_map) in enumerate(pair_outputs.items(), start=1):
        shuffled = method_keys.copy()
        rng.shuffle(shuffled)
        answer_key[pid] = {lbl: mkey for lbl, mkey in zip(labels, shuffled)}

        # Save 2x2 grid (much larger and clearer on mobile Google Forms than a 1x4 strip)
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2), dpi=150)
        for ax, lbl, mkey in zip(axes.ravel(), labels, shuffled):
            im = np.clip(res_map[mkey], 0, 1)
            ax.imshow(im)
            ax.set_title(f"Opsi {lbl}", fontsize=14, fontweight="bold", pad=6)
            ax.axis("off")
            save_rgb(indiv_dir / f"Q{q_idx}_{lbl}.png", im)

        fig.suptitle(
            f"Pertanyaan {q_idx} — Mana hasil komposit yang terlihat paling realistis?",
            fontsize=14,
            fontweight="bold",
            y=0.99,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(study_dir / f"Q{q_idx}_blind_{pid}.png", bbox_inches="tight")
        plt.close(fig)

    key_path = study_dir / "answer_key.json"
    key_path.write_text(json.dumps(answer_key, indent=2), encoding="utf-8")
    return key_path


def run_full_experiment(
    eps: float = 1e-6,
    feather_radius: int = 3,
    harm_strength: float = 1.0,
    force_trimaps: bool = False,
) -> Dict[str, object]:
    """Execute the full Track M reproducible pipeline from data/raw/."""
    set_deterministic_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tables_dir = OUT_DIR / "tables"
    grids_dir = OUT_DIR / "grids"
    comp_dir = OUT_DIR / "composites"
    matte_dir = OUT_DIR / "mattes"
    for d in (tables_dir, grids_dir, comp_dir, matte_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()

    # 1. Inspect EXIF metadata on all raw photos
    exif_records = inspect_raw_exif(RAW_DIR)
    df_exif = pd.DataFrame(exif_records)
    df_exif.to_csv(tables_dir / "exif_audit.csv", index=False)

    # 2. Ensure self-made trimaps and 200x200 GT crops exist
    ensure_trimaps_and_gt_crops(force=force_trimaps)

    # 3. Run Closed-Form Matting on all 5 foreground objects
    matting_cache: Dict[str, Dict[str, np.ndarray]] = {}
    for name, cfg in FOREGROUNDS.items():
        fg_rgb = load_image_rgb(RAW_DIR / cfg["file"], crop_norm=cfg["crop"], max_dim=FG_MAX_DIM)
        trimap = load_gray_u8(TRIMAP_DIR / f"{name}_trimap.png", target_hw=fg_rgb.shape[:2])
        t_m = time.perf_counter()
        alpha, fg_clean = solve_matte_multiscale_safe(fg_rgb, trimap, eps=eps, win_radius=1)
        dt_m = time.perf_counter() - t_m

        save_gray(matte_dir / f"{name}_alpha.png", alpha)
        matting_cache[name] = {
            "fg_rgb": fg_rgb,
            "fg_clean": fg_clean,
            "trimap": trimap,
            "alpha": alpha,
            "time_s": dt_m,
        }

    save_matting_overview(matting_cache, grids_dir / "matting_overview.png")

    # 4. Evaluate SAD & MSE on the 200x200 unknown-region crops (>=2 required; we evaluate 3)
    matte_rows = []
    for cname in ["koala", "cat_ears", "inhaler"]:
        rgb_c = load_image_rgb(GT_CROP_DIR / f"{cname}_200x200_rgb.png")
        tri_c = load_gray_u8(GT_CROP_DIR / f"{cname}_200x200_trimap.png")
        gt_c = load_gray_u8(GT_CROP_DIR / f"{cname}_200x200_gt_alpha.png").astype(np.float32) / 255.0

        alpha_cf = closed_form_matting(rgb_c, tri_c, eps=eps, win_radius=1)
        # Compare against binary trimap threshold baseline (no matting refinement)
        alpha_bin = (tri_c >= 200).astype(np.float32)

        m_cf = compute_matte_metrics(alpha_cf, gt_c, tri_c)
        m_bin = compute_matte_metrics(alpha_bin, gt_c, tri_c)
        matte_rows.append(
            {
                "object": cname,
                "edge_type": FOREGROUNDS[cname]["edge_type"],
                "unknown_pixels": m_cf["unknown_pixels"],
                "CF_SAD": round(m_cf["SAD"], 2),
                "CF_MSE": round(m_cf["MSE"], 5),
                "Binary_SAD": round(m_bin["SAD"], 2),
                "Binary_MSE": round(m_bin["MSE"], 5),
            }
        )
    df_matte = pd.DataFrame(matte_rows)
    df_matte.to_csv(tables_dir / "matte_sad_mse.csv", index=False)

    # 5. Composite all 5 pairs and collect Lab stats + GT PSNR/SSIM/LPIPS
    lab_rows = []
    gt_rows = []
    pair_outputs: Dict[str, Dict[str, np.ndarray]] = {}
    pair1_data: Dict[str, object] = {}

    for p in PAIRS:
        pid = p["id"]
        fg_item = matting_cache[p["fg"]]
        bg_cfg = BACKGROUNDS[p["bg"]]
        bg_rgb = load_image_rgb(RAW_DIR / bg_cfg["file"], crop_norm=bg_cfg["crop"], max_dim=BG_MAX_DIM)

        gt_real = None
        center_xy = p["center_xy"]
        scale = p["scale"]
        angle_deg = p["angle_deg"]
        roi_box = None

        if p["gt_bg"] is not None:
            gt_cfg = BACKGROUNDS[p["gt_bg"]]
            gt_real = load_image_rgb(RAW_DIR / gt_cfg["file"], crop_norm=gt_cfg["crop"], max_dim=BG_MAX_DIM)
            # Align empty desk to real GT frame so background matches pixel-for-pixel
            bg_rgb, _ = align_empty_desk_to_gt(bg_rgb, gt_real)
            center_xy, scale, angle_deg, roi_box = estimate_gt_inhaler_pose(
                bg_rgb, gt_real, fg_item["alpha"]
            )

        fg_canvas, alpha_canvas = place_foreground_on_canvas(
            fg_item["fg_clean"],
            fg_item["alpha"],
            bg_rgb.shape[:2],
            center_xy=center_xy,
            scale=scale,
            angle_deg=angle_deg,
        )

        # Harmonization (Lab mean & std matching)
        fg_harm = harmonize_lab(fg_canvas, bg_rgb, alpha_canvas, strength=harm_strength)

        # Lab stats before vs after harmonization
        stats_before = compute_lab_stats(fg_canvas, bg_rgb, alpha_canvas)
        stats_after = compute_lab_stats(fg_harm, bg_rgb, alpha_canvas)
        lab_rows.append(
            {
                "pair": pid,
                "lighting_mismatch": p["lighting_mismatch"],
                "diff_mu_L_before": round(stats_before["diff_mean_L"], 2),
                "diff_mu_a_before": round(stats_before["diff_mean_a"], 2),
                "diff_mu_b_before": round(stats_before["diff_mean_b"], 2),
                "diff_std_L_before": round(stats_before["diff_std_L"], 2),
                "delta_E_before": round(stats_before["delta_E_mean"], 2),
                "diff_mu_L_after": round(stats_after["diff_mean_L"], 2),
                "diff_mu_a_after": round(stats_after["diff_mean_a"], 2),
                "diff_mu_b_after": round(stats_after["diff_mean_b"], 2),
                "diff_std_L_after": round(stats_after["diff_std_L"], 2),
                "delta_E_after": round(stats_after["delta_E_mean"], 2),
            }
        )

        # 4 Blending Variants
        comp_alpha_raw = alpha_feather_blend(fg_canvas, bg_rgb, alpha_canvas, feather_radius=feather_radius)
        comp_alpha_harm = alpha_feather_blend(fg_harm, bg_rgb, alpha_canvas, feather_radius=feather_radius)
        comp_poisson_raw = poisson_normal_clone(fg_canvas, bg_rgb, alpha_canvas, mask_threshold=0.5, dilate_px=2)
        comp_poisson_harm = poisson_normal_clone(fg_harm, bg_rgb, alpha_canvas, mask_threshold=0.5, dilate_px=2)

        res_map = {
            "alpha_raw": comp_alpha_raw,
            "alpha_harm": comp_alpha_harm,
            "poisson_raw": comp_poisson_raw,
            "poisson_harm": comp_poisson_harm,
        }
        pair_outputs[pid] = res_map

        for mname, img_out in res_map.items():
            save_rgb(comp_dir / f"{pid}_{mname}.png", img_out)

        save_pair_comparison_grid(
            pid,
            fg_item["fg_rgb"],
            fg_item["trimap"],
            fg_item["alpha"],
            bg_rgb,
            res_map,
            p["zoom_box_norm"],
            grids_dir / f"grid_{pid}.png",
            gt_real=gt_real,
        )

        if gt_real is not None:
            pair1_data = {
                "fg_raw": fg_canvas,
                "fg_harm": fg_harm,
                "bg_aligned": bg_rgb,
                "alpha_canvas": alpha_canvas,
                "gt_real": gt_real,
                "roi_box": roi_box,
            }
            for mname, img_out in res_map.items():
                cm = compute_composite_metrics(img_out, gt_real, roi_box=roi_box)
                gt_rows.append(
                    {
                        "pair": pid,
                        "method": mname,
                        "PSNR_full": round(cm["PSNR"], 3),
                        "SSIM_full": round(cm["SSIM"], 4),
                        "LPIPS_full": round(cm["LPIPS"], 4),
                        "PSNR_roi": round(cm["PSNR_roi"], 3),
                        "SSIM_roi": round(cm["SSIM_roi"], 4),
                        "LPIPS_roi": round(cm["LPIPS_roi"], 4),
                    }
                )

    df_lab = pd.DataFrame(lab_rows)
    df_lab.to_csv(tables_dir / "lab_harmonization_stats.csv", index=False)

    df_gt = pd.DataFrame(gt_rows)
    df_gt.to_csv(tables_dir / "gt_composite_metrics.csv", index=False)

    # 6. Run Ablation Studies (>= 4 values)
    df_eps, df_feather, df_strength = run_ablation_studies(matting_cache, pair1_data, OUT_DIR)

    # 7. Generate randomized blind sheets for >= 5 human respondents
    key_path = build_blind_user_study(pair_outputs, OUT_DIR, seed=SEED)

    total_s = time.perf_counter() - t0
    summary = {
        "total_time_s": round(total_s, 2),
        "exif_count": len(df_exif),
        "matte_metrics": df_matte.to_dict(orient="records"),
        "gt_metrics": df_gt.to_dict(orient="records"),
        "lab_stats": df_lab.to_dict(orient="records"),
        "blind_key_path": str(key_path),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "df_exif": df_exif,
        "df_matte": df_matte,
        "df_gt": df_gt,
        "df_lab": df_lab,
        "df_eps": df_eps,
        "df_feather": df_feather,
        "df_strength": df_strength,
        "total_time_s": total_s,
    }


def run_live_demo(
    fg_path: str | Path,
    mask_or_trimap_path: str | Path,
    bg_path: str | Path,
    out_dir: str | Path,
    eps: float = 1e-6,
    feather_radius: int = 3,
    harm_strength: float = 1.0,
    fg_erode: int = 8,
    bg_dilate: int = 14,
    center_x: float = 0.5,
    center_y: float = 0.65,
    scale: float = 0.35,
    angle_deg: float = 0.0,
    max_dim: int = 720,
) -> Path:
    """Live demo mode for unseen lecturer input (accepts any FG, mask/trimap, and BG path).

    Automatically detects whether `mask_or_trimap_path` is already a 3-level trimap
    (contains mid-gray unknown pixels 10..245) or a binary mask (converts to trimap
    using `fg_erode` and `bg_dilate`).
    """
    set_deterministic_seed(SEED)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fg_rgb = load_image_rgb(fg_path, max_dim=max_dim)
    bg_rgb = load_image_rgb(bg_path, max_dim=max_dim)
    raw_mask = load_gray_u8(mask_or_trimap_path, target_hw=fg_rgb.shape[:2])

    # Auto-detect trimap vs binary mask
    has_unknown = np.any((raw_mask > 20) & (raw_mask < 235))
    if has_unknown:
        trimap = np.where(raw_mask >= 235, 255, np.where(raw_mask <= 20, 0, 128)).astype(np.uint8)
        mask_kind = "3-level trimap"
    else:
        trimap = build_trimap_from_mask(raw_mask > 127, fg_erode=fg_erode, bg_dilate=bg_dilate)
        mask_kind = f"binary mask -> trimap (erode={fg_erode}, dilate={bg_dilate})"

    t0 = time.perf_counter()
    alpha, fg_clean = solve_matte_multiscale_safe(fg_rgb, trimap, eps=eps, win_radius=1)
    t_matte = time.perf_counter() - t0

    fg_canvas, alpha_canvas = place_foreground_on_canvas(
        fg_clean,
        alpha,
        bg_rgb.shape[:2],
        center_xy=(center_x, center_y),
        scale=scale,
        angle_deg=angle_deg,
    )
    fg_harm = harmonize_lab(fg_canvas, bg_rgb, alpha_canvas, strength=harm_strength)

    stats_before = compute_lab_stats(fg_canvas, bg_rgb, alpha_canvas)
    stats_after = compute_lab_stats(fg_harm, bg_rgb, alpha_canvas)

    alpha_raw = alpha_feather_blend(fg_canvas, bg_rgb, alpha_canvas, feather_radius=feather_radius)
    alpha_harm = alpha_feather_blend(fg_harm, bg_rgb, alpha_canvas, feather_radius=feather_radius)
    poisson_raw = poisson_normal_clone(fg_canvas, bg_rgb, alpha_canvas, mask_threshold=0.5, dilate_px=2)
    poisson_harm = poisson_normal_clone(fg_harm, bg_rgb, alpha_canvas, mask_threshold=0.5, dilate_px=2)

    save_gray(out_dir / "trimap.png", trimap)
    save_gray(out_dir / "alpha_matte.png", alpha)
    save_rgb(out_dir / "alpha_raw.png", alpha_raw)
    save_rgb(out_dir / "alpha_harm.png", alpha_harm)
    save_rgb(out_dir / "poisson_raw.png", poisson_raw)
    save_rgb(out_dir / "poisson_harm.png", poisson_harm)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.2), dpi=140)
    panels = [
        ("Input Foreground", fg_rgb),
        (f"Trimap ({mask_kind})", trimap),
        (f"Closed-Form Matte (eps={eps:.0e}, {t_matte:.2f}s)", alpha),
        (f"Alpha Feather (r={feather_radius}) + Harm (s={harm_strength})", alpha_harm),
        (f"Poisson NORMAL_CLONE (Raw)", poisson_raw),
        (f"Poisson NORMAL_CLONE + Harm (s={harm_strength})", poisson_harm),
    ]
    for ax, (title, im) in zip(axes.ravel(), panels):
        if im.ndim == 2:
            ax.imshow(im, cmap="gray", vmin=0, vmax=(255 if im.dtype == np.uint8 else 1.0))
        else:
            ax.imshow(np.clip(im, 0, 1))
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    fig.suptitle(
        f"Live Demo Unseen Input | Lab ΔE: {stats_before['delta_E_mean']:.2f} → {stats_after['delta_E_mean']:.2f}",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    grid_path = out_dir / "live_demo_grid.png"
    plt.savefig(grid_path, bbox_inches="tight")
    plt.close(fig)

    print(f"[Live Demo] Completed in {time.perf_counter() - t0:.2f}s (matting: {t_matte:.2f}s)")
    print(f"[Live Demo] Mask input detected as: {mask_kind}")
    print(
        f"[Live Demo] Lab Mean ΔE (FG vs BG): before={stats_before['delta_E_mean']:.2f} "
        f"-> after={stats_after['delta_E_mean']:.2f}"
    )
    print(f"[Live Demo] Saved comparison grid to: {grid_path}")
    return grid_path
