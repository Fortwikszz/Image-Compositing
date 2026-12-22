"""CIE Lab color harmonization (mean & standard deviation matching per channel)."""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np


def _rgb_to_lab_f32(img_rgb: np.ndarray) -> np.ndarray:
    """Convert float32 RGB in [0, 1] to OpenCV float32 CIE Lab.

    OpenCV float32 Lab ranges:
      L* in [0, 100], a* in [-127, 127], b* in [-127, 127].
    """
    return cv2.cvtColor(np.clip(img_rgb, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)


def _lab_to_rgb_f32(img_lab: np.ndarray) -> np.ndarray:
    """Convert OpenCV float32 CIE Lab back to float32 RGB in [0, 1]."""
    lab = img_lab.astype(np.float32).copy()
    lab[..., 0] = np.clip(lab[..., 0], 0.0, 100.0)
    lab[..., 1] = np.clip(lab[..., 1], -127.0, 127.0)
    lab[..., 2] = np.clip(lab[..., 2], -127.0, 127.0)
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def _get_bg_context_mask(alpha: np.ndarray, bg_pad: int = 80, use_local_bg: bool = True) -> np.ndarray:
    """Select background pixels surrounding the pasted object (or full background)."""
    fg_mask = alpha > 0.5
    if not np.any(fg_mask):
        return np.ones(alpha.shape, dtype=bool)
    if not use_local_bg:
        return ~fg_mask

    ys, xs = np.where(fg_mask)
    h, w = alpha.shape
    y0 = max(0, int(ys.min()) - bg_pad)
    y1 = min(h, int(ys.max()) + bg_pad + 1)
    x0 = max(0, int(xs.min()) - bg_pad)
    x1 = min(w, int(xs.max()) + bg_pad + 1)

    roi = np.zeros((h, w), dtype=bool)
    roi[y0:y1, x0:x1] = True
    bg_ctx = roi & (~fg_mask)
    if bg_ctx.sum() < 100:
        bg_ctx = ~fg_mask
    return bg_ctx


def compute_lab_stats(
    fg_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    alpha: np.ndarray,
    use_local_bg: bool = True,
    bg_pad: int = 80,
) -> Dict[str, float]:
    """Compute per-channel Lab mean and std for foreground vs. background."""
    fg_lab = _rgb_to_lab_f32(fg_rgb)
    bg_lab = _rgb_to_lab_f32(bg_rgb)

    fg_mask = alpha > 0.5
    bg_mask = _get_bg_context_mask(alpha, bg_pad=bg_pad, use_local_bg=use_local_bg)

    fg_px = fg_lab[fg_mask]
    bg_px = bg_lab[bg_mask]

    fg_mean = fg_px.mean(axis=0)
    fg_std = fg_px.std(axis=0)
    bg_mean = bg_px.mean(axis=0)
    bg_std = bg_px.std(axis=0)

    d_mean = np.abs(fg_mean - bg_mean)
    d_std = np.abs(fg_std - bg_std)
    delta_e_mean = float(np.linalg.norm(fg_mean - bg_mean))

    return {
        "fg_mean_L": float(fg_mean[0]),
        "fg_mean_a": float(fg_mean[1]),
        "fg_mean_b": float(fg_mean[2]),
        "fg_std_L": float(fg_std[0]),
        "fg_std_a": float(fg_std[1]),
        "fg_std_b": float(fg_std[2]),
        "bg_mean_L": float(bg_mean[0]),
        "bg_mean_a": float(bg_mean[1]),
        "bg_mean_b": float(bg_mean[2]),
        "bg_std_L": float(bg_std[0]),
        "bg_std_a": float(bg_std[1]),
        "bg_std_b": float(bg_std[2]),
        "diff_mean_L": float(d_mean[0]),
        "diff_mean_a": float(d_mean[1]),
        "diff_mean_b": float(d_mean[2]),
        "diff_std_L": float(d_std[0]),
        "diff_std_a": float(d_std[1]),
        "diff_std_b": float(d_std[2]),
        "delta_E_mean": delta_e_mean,
    }


def harmonize_lab(
    fg_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    alpha: np.ndarray,
    strength: float = 1.0,
    use_local_bg: bool = True,
    bg_pad: int = 80,
    std_ratio_clip: Tuple[float, float] = (0.35, 2.5),
) -> np.ndarray:
    """Match foreground mean and standard deviation to background per CIE Lab channel.

    Formula per channel c in {L*, a*, b*}:
        FG_matched_c = ((FG_c - mu_FG_c) / max(sigma_FG_c, 1e-4)) * sigma_BG_c + mu_BG_c
    Then linearly blended with original FG using `strength` in [0, 1].
    """
    fg_lab = _rgb_to_lab_f32(fg_rgb)
    bg_lab = _rgb_to_lab_f32(bg_rgb)

    fg_mask = alpha > 0.5
    if not np.any(fg_mask):
        return fg_rgb.copy()

    bg_mask = _get_bg_context_mask(alpha, bg_pad=bg_pad, use_local_bg=use_local_bg)
    fg_px = fg_lab[fg_mask]
    bg_px = bg_lab[bg_mask]

    fg_mean = fg_px.mean(axis=0)
    fg_std = np.maximum(fg_px.std(axis=0), 1e-4)
    bg_mean = bg_px.mean(axis=0)
    bg_std = np.maximum(bg_px.std(axis=0), 1e-4)

    ratio = np.clip(bg_std / fg_std, std_ratio_clip[0], std_ratio_clip[1])

    out_lab = fg_lab.copy()
    for ch in range(3):
        transferred = (fg_lab[..., ch] - fg_mean[ch]) * ratio[ch] + bg_mean[ch]
        out_lab[..., ch] = (1.0 - strength) * fg_lab[..., ch] + strength * transferred

    return _lab_to_rgb_f32(out_lab)
