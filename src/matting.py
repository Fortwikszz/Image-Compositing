"""Closed-form alpha matting (Levin et al., 2008) and trimap utilities."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def build_trimap_from_mask(
    binary_mask: np.ndarray,
    fg_erode: int = 10,
    bg_dilate: int = 16,
) -> np.ndarray:
    """Convert a binary foreground mask into a 3-level uint8 trimap.

    Encoding:
      - 255: definite foreground (eroded interior)
      - 128: unknown boundary band
      -   0: definite background (outside dilated mask)
    """
    mask_u8 = (binary_mask > 0).astype(np.uint8) * 255
    if fg_erode > 0:
        k_fg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * fg_erode + 1, 2 * fg_erode + 1))
        definite_fg = cv2.erode(mask_u8, k_fg, iterations=1)
    else:
        definite_fg = mask_u8.copy()

    if bg_dilate > 0:
        k_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bg_dilate + 1, 2 * bg_dilate + 1))
        possible_fg = cv2.dilate(mask_u8, k_bg, iterations=1)
    else:
        possible_fg = mask_u8.copy()

    trimap = np.zeros_like(mask_u8, dtype=np.uint8)
    trimap[possible_fg > 0] = 128
    trimap[definite_fg > 0] = 255
    return trimap


def compute_matting_laplacian(
    image_rgb: np.ndarray,
    known_mask: np.ndarray,
    eps: float = 1e-6,
    win_radius: int = 1,
) -> sp.csc_matrix:
    """Assemble the Levin et al. (2008) Closed-Form Matting Laplacian matrix L.

    Under the local color-line assumption, alpha_i = a_k^T I_i + b_k inside each
    3x3 window w_k. Eliminating (a_k, b_k) yields a quadratic form alpha^T L alpha
    whose entries sum over all windows containing pixels (i, j) that overlap the
    unknown region.

    Args:
        image_rgb: Float32/64 RGB image in [0, 1], shape (H, W, 3).
        known_mask: Boolean mask (H, W) that is True for definite FG/BG pixels.
        eps: Regularization constant preventing singular local 3x3 covariances.
        win_radius: Half-window size (1 -> 3x3 window, |w_k| = 9).

    Returns:
        Sparse CSC matrix L of shape (H*W, H*W).
    """
    img = np.asarray(image_rgb, dtype=np.float64)
    h, w, c = img.shape
    assert c == 3, "Expected RGB image with 3 channels"

    win_size = (2 * win_radius + 1) ** 2
    eye3 = np.eye(3, dtype=np.float64)

    # Only windows that touch at least one unknown pixel contribute to the unknown solve
    eroded_known = cv2.erode(
        known_mask.astype(np.uint8),
        np.ones((2 * win_radius + 1, 2 * win_radius + 1), dtype=np.uint8),
    ).astype(bool)

    ys, xs = np.where(~eroded_known[win_radius : h - win_radius, win_radius : w - win_radius])
    ys = ys + win_radius
    xs = xs + win_radius
    n_win = len(ys)

    if n_win == 0:
        return sp.csc_matrix((h * w, h * w), dtype=np.float64)

    # Gather all 3x3 patches around unknown-touching window centers in vectorized form
    offsets = [(dy, dx) for dy in range(-win_radius, win_radius + 1) for dx in range(-win_radius, win_radius + 1)]
    win_inds = np.empty((n_win, win_size), dtype=np.int32)
    win_vals = np.empty((n_win, win_size, 3), dtype=np.float64)

    for k, (dy, dx) in enumerate(offsets):
        py = ys + dy
        px = xs + dx
        win_inds[:, k] = py * w + px
        win_vals[:, k, :] = img[py, px, :]

    # Local mean mu_k: (n_win, 1, 3) and centered colors X_k: (n_win, win_size, 3)
    mu = win_vals.mean(axis=1, keepdims=True)
    diff = win_vals - mu

    # Local covariance Sigma_k + (eps / |w_k|) * I_3: shape (n_win, 3, 3)
    cov = np.einsum("nki,nkj->nij", diff, diff) / float(win_size)
    cov += (eps / float(win_size)) * eye3[None, :, :]

    # Solve cov @ Y = diff^T -> Y has shape (n_win, 3, win_size)
    inv_diff_t = np.linalg.solve(cov, np.transpose(diff, (0, 2, 1)))
    # Affinity matrix per window: (1 + diff @ inv(cov) @ diff^T) / |w_k|
    affinity = (1.0 + np.einsum("nki,nij->nkj", diff, inv_diff_t)) / float(win_size)
    # Local Laplacian block: I - affinity
    eye_w = np.eye(win_size, dtype=np.float64)[None, :, :]
    vals = (eye_w - affinity).ravel()

    rows = np.repeat(win_inds, win_size, axis=1).ravel()
    cols = np.tile(win_inds, (1, win_size)).ravel()

    L = sp.coo_matrix((vals, (rows, cols)), shape=(h * w, h * w), dtype=np.float64).tocsc()
    return L


def closed_form_matting(
    image_rgb: np.ndarray,
    trimap: np.ndarray,
    eps: float = 1e-6,
    win_radius: int = 1,
    lam: float = 100.0,
    prefer_pymatting: bool = False,
) -> np.ndarray:
    """Solve for the continuous alpha matte in [0, 1] using Closed-Form Matting.

    Solves the sparse linear system:
        (L + lam * D_S) * alpha = lam * b_S
    where D_S is a diagonal indicator for known pixels (trimap == 0 or 255)
    and b_S is 1 on definite foreground (trimap == 255), 0 elsewhere.

    Args:
        image_rgb: Float32/64 RGB image in [0, 1], shape (H, W, 3).
        trimap: Uint8 trimap (0 = BG, 128 = unknown, 255 = FG), shape (H, W).
        eps: Color-line covariance regularization parameter.
        win_radius: Window half-size (default 1 -> 3x3 windows).
        lam: Constraint weight on known trimap pixels.
        prefer_pymatting: If True and pymatting is installed, use pymatting.estimate_alpha_cf.

    Returns:
        Float32 alpha matte of shape (H, W) in [0, 1].
    """
    if prefer_pymatting:
        try:
            from pymatting import estimate_alpha_cf

            alpha_pm = estimate_alpha_cf(
                np.asarray(image_rgb, dtype=np.float64),
                np.asarray(trimap, dtype=np.float64) / 255.0,
                laplacian_kwargs={"epsilon": eps, "radius": win_radius},
            )
            return np.clip(alpha_pm, 0.0, 1.0).astype(np.float32)
        except ImportError:
            pass

    h, w = trimap.shape
    is_fg = trimap >= 250
    is_bg = trimap <= 5
    known = is_fg | is_bg

    if np.all(known):
        return is_fg.astype(np.float32)

    L = compute_matting_laplacian(image_rgb, known, eps=eps, win_radius=win_radius)

    # Solve only for unknown pixels by eliminating known values into the RHS
    # (much faster and exact equivalent of lam -> infinity hard constraints)
    unknown_idx = np.flatnonzero(~known.ravel())
    known_idx = np.flatnonzero(known.ravel())
    known_alpha = is_fg.ravel()[known_idx].astype(np.float64)

    # With finite lambda (exact paper formulation) we can solve full or reduced system:
    # Full system: (L + lam * diag(known)) alpha = lam * is_fg
    # Using reduced system when lam is large or direct spsolve on unknown block:
    L_uu = L[unknown_idx][:, unknown_idx]
    L_uk = L[unknown_idx][:, known_idx]
    rhs = -L_uk.dot(known_alpha)

    # Small diagonal jitter for numerical stability
    L_uu = L_uu + sp.diags(np.full(len(unknown_idx), 1e-10, dtype=np.float64))
    alpha_u = spla.spsolve(L_uu.tocsc(), rhs)

    alpha = np.zeros(h * w, dtype=np.float64)
    alpha[known_idx] = known_alpha
    alpha[unknown_idx] = alpha_u
    return np.clip(alpha.reshape(h, w), 0.0, 1.0).astype(np.float32)


def decontaminate_foreground(
    image_rgb: np.ndarray,
    alpha: np.ndarray,
    blur_sigma: float = 5.0,
) -> np.ndarray:
    """Estimate clean foreground color F near semi-transparent edges.

    Uses blurred pure-foreground color extrapolation to reduce background
    color spill on fractional-alpha pixels (0.02 < alpha < 0.98).
    """
    img = np.asarray(image_rgb, dtype=np.float32)
    a = np.asarray(alpha, dtype=np.float32)[..., None]

    # Confident foreground mask
    conf = np.clip((a - 0.85) / 0.15, 0.0, 1.0)
    ksize = max(3, int(round(blur_sigma * 4)) | 1)
    num = cv2.GaussianBlur(img * conf, (ksize, ksize), blur_sigma)
    den = cv2.GaussianBlur(conf, (ksize, ksize), blur_sigma)
    den3 = den[..., None] if den.ndim == 2 else den
    fg_extrap = num / np.maximum(den3, 1e-5)

    # Keep original image where confident FG; smoothly blend extrapolated FG in thin edges
    weight = np.clip(a, 0.0, 1.0)
    fg_clean = weight * img + (1.0 - weight) * fg_extrap
    # Outside any support, fall back to original
    fg_clean = np.where((a > 0.01) & (den3 > 1e-4), fg_clean, img)
    return np.clip(fg_clean, 0.0, 1.0).astype(np.float32)


def solve_matte_multiscale_safe(
    image_rgb: np.ndarray,
    trimap: np.ndarray,
    eps: float = 1e-6,
    win_radius: int = 1,
    max_solve_dim: int = 720,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run closed-form matting at a tractable resolution if input is very large."""
    h, w = trimap.shape
    if max(h, w) <= max_solve_dim:
        alpha = closed_form_matting(image_rgb, trimap, eps=eps, win_radius=win_radius)
        fg_clean = decontaminate_foreground(image_rgb, alpha)
        return alpha, fg_clean

    scale = max_solve_dim / float(max(h, w))
    sw, sh = int(round(w * scale)), int(round(h * scale))
    img_s = cv2.resize(image_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    tri_s = cv2.resize(trimap, (sw, sh), interpolation=cv2.INTER_NEAREST)
    alpha_s = closed_form_matting(img_s, tri_s, eps=eps, win_radius=win_radius)
    alpha = cv2.resize(alpha_s, (w, h), interpolation=cv2.INTER_LINEAR)
    # Enforce hard known constraints from original trimap
    alpha = np.where(trimap >= 250, 1.0, np.where(trimap <= 5, 0.0, alpha)).astype(np.float32)
    fg_clean = decontaminate_foreground(image_rgb, alpha)
    return alpha, fg_clean
