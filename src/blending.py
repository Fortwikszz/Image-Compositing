"""Compositing and blending methods: Alpha Blending (Feathering) & Poisson NORMAL_CLONE."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def place_foreground_on_canvas(
    fg_rgb: np.ndarray,
    alpha: np.ndarray,
    bg_shape: Tuple[int, int],
    center_xy: Tuple[float, float],
    scale: float = 1.0,
    angle_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scale, rotate, and place cropped foreground + alpha onto a background-sized canvas.

    Args:
        fg_rgb: Float32 RGB foreground crop in [0, 1], shape (fh, fw, 3).
        alpha: Float32 alpha matte in [0, 1], shape (fh, fw).
        bg_shape: Target (H, W) of the background image.
        center_xy: Normalized (cx, cy) in [0, 1] on the background image.
        scale: Relative scale factor applied to foreground width relative to bg width
               if scale <= 1.0, or direct pixel scale if caller passes ratio.
               Specifically: target_fg_w = scale * bg_w.
        angle_deg: Counter-clockwise rotation in degrees around the foreground center.

    Returns:
        (fg_canvas, alpha_canvas) both sized to bg_shape.
    """
    bh, bw = bg_shape
    fh, fw = alpha.shape

    # Tight bounding box around non-zero alpha so rotation/scaling is centered on the object
    ys, xs = np.where(alpha > 0.02)
    if len(ys) == 0:
        return np.zeros((bh, bw, 3), dtype=np.float32), np.zeros((bh, bw), dtype=np.float32)

    pad = 8
    y0, y1 = max(0, int(ys.min()) - pad), min(fh, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(fw, int(xs.max()) + pad + 1)

    fg_tight = fg_rgb[y0:y1, x0:x1]
    a_tight = alpha[y0:y1, x0:x1]
    th, tw = a_tight.shape

    # Rotate with expanded bounds so nothing clips
    if abs(angle_deg) > 1e-3:
        rad = np.deg2rad(angle_deg)
        cos_a, sin_a = abs(np.cos(rad)), abs(np.sin(rad))
        nw = int(np.ceil(tw * cos_a + th * sin_a))
        nh = int(np.ceil(tw * sin_a + th * cos_a))
        M = cv2.getRotationMatrix2D((tw / 2.0, th / 2.0), angle_deg, 1.0)
        M[0, 2] += (nw - tw) / 2.0
        M[1, 2] += (nh - th) / 2.0
        fg_tight = cv2.warpAffine(
            fg_tight, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        a_tight = cv2.warpAffine(
            a_tight, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        th, tw = nh, nw

    # Resize to target width = scale * bw
    target_w = max(8, int(round(scale * bw)))
    target_h = max(8, int(round(target_w * (th / float(tw)))))
    interp = cv2.INTER_AREA if target_w < tw else cv2.INTER_CUBIC
    fg_rs = cv2.resize(fg_tight, (target_w, target_h), interpolation=interp)
    a_rs = np.clip(cv2.resize(a_tight, (target_w, target_h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)

    fg_canvas = np.zeros((bh, bw, 3), dtype=np.float32)
    a_canvas = np.zeros((bh, bw), dtype=np.float32)

    cx = int(round(center_xy[0] * bw))
    cy = int(round(center_xy[1] * bh))
    dst_x0 = cx - target_w // 2
    dst_y0 = cy - target_h // 2

    # Clip to background boundaries cleanly
    src_x0 = max(0, -dst_x0)
    src_y0 = max(0, -dst_y0)
    dst_x0_c = max(0, dst_x0)
    dst_y0_c = max(0, dst_y0)

    copy_w = min(target_w - src_x0, bw - dst_x0_c)
    copy_h = min(target_h - src_y0, bh - dst_y0_c)

    if copy_w > 0 and copy_h > 0:
        fg_canvas[dst_y0_c : dst_y0_c + copy_h, dst_x0_c : dst_x0_c + copy_w] = fg_rs[
            src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
        ]
        a_canvas[dst_y0_c : dst_y0_c + copy_h, dst_x0_c : dst_x0_c + copy_w] = a_rs[
            src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
        ]

    return fg_canvas, a_canvas


def alpha_feather_blend(
    fg_canvas: np.ndarray,
    bg_rgb: np.ndarray,
    alpha_canvas: np.ndarray,
    feather_radius: int = 3,
) -> np.ndarray:
    """Baseline compositing: Gaussian feathering on alpha + standard alpha equation.

    Compositing equation:
        C = alpha_feathered * F + (1 - alpha_feathered) * B
    """
    a = np.clip(alpha_canvas.astype(np.float32), 0.0, 1.0)
    if feather_radius > 0:
        ksize = 2 * int(feather_radius) + 1
        a = cv2.GaussianBlur(a, (ksize, ksize), sigmaX=0)
    a3 = a[..., None]
    comp = a3 * fg_canvas.astype(np.float32) + (1.0 - a3) * bg_rgb.astype(np.float32)
    return np.clip(comp, 0.0, 1.0).astype(np.float32)


def poisson_normal_clone(
    fg_canvas: np.ndarray,
    bg_rgb: np.ndarray,
    alpha_canvas: np.ndarray,
    mask_threshold: float = 0.5,
    dilate_px: int = 2,
) -> np.ndarray:
    """Poisson blending via OpenCV cv2.NORMAL_CLONE (required for D2 mod 3 = 1).

    Solves the Poisson PDE div(grad C) = div(grad F) inside the mask Omega,
    subject to Dirichlet boundary condition C|_{dOmega} = B|_{dOmega}.
    """
    mask_u8 = (alpha_canvas >= mask_threshold).astype(np.uint8) * 255
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask_u8 = cv2.dilate(mask_u8, k, iterations=1)

    # Ensure 1-pixel border margin so cv2.seamlessClone never goes out of bounds
    mask_u8[0, :] = 0
    mask_u8[-1, :] = 0
    mask_u8[:, 0] = 0
    mask_u8[:, -1] = 0

    ys, xs = np.where(mask_u8 > 0)
    if len(ys) == 0:
        return bg_rgb.copy()

    # cv2.seamlessClone aligns the bounding-box center of `mask_u8` to `center`
    cx = int(round((int(xs.min()) + int(xs.max())) / 2.0))
    cy = int(round((int(ys.min()) + int(ys.max())) / 2.0))

    src_u8 = np.clip(fg_canvas * 255.0, 0, 255).round().astype(np.uint8)
    dst_u8 = np.clip(bg_rgb * 255.0, 0, 255).round().astype(np.uint8)

    # OpenCV expects BGR
    src_bgr = cv2.cvtColor(src_u8, cv2.COLOR_RGB2BGR)
    dst_bgr = cv2.cvtColor(dst_u8, cv2.COLOR_RGB2BGR)

    cloned_bgr = cv2.seamlessClone(src_bgr, dst_bgr, mask_u8, (cx, cy), cv2.NORMAL_CLONE)
    cloned_rgb = cv2.cvtColor(cloned_bgr, cv2.COLOR_BGR2RGB)
    return cloned_rgb.astype(np.float32) / 255.0
