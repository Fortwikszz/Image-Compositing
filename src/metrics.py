"""Quantitative evaluation metrics for Track M (SAD, MSE, PSNR, SSIM, LPIPS)."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


_LPIPS_MODEL = None


def _get_lpips_model():
    """Lazy-load pretrained LPIPS AlexNet model (downloads weights at runtime, not committed)."""
    global _LPIPS_MODEL
    if _LPIPS_MODEL is None:
        import lpips
        import torch

        torch.manual_seed(42)
        # PyTorch >= 2.6 defaults torch.load to weights_only=True, which rejects
        # lpips 0.1.4's legacy pickle weight file inside site-packages/lpips/weights/.
        orig_load = torch.load

        def _compat_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return orig_load(*args, **kwargs)

        torch.load = _compat_load
        try:
            _LPIPS_MODEL = lpips.LPIPS(net="alex")
        finally:
            torch.load = orig_load
        _LPIPS_MODEL.eval()
    return _LPIPS_MODEL


def compute_matte_metrics(
    alpha_pred: np.ndarray,
    alpha_gt: np.ndarray,
    trimap: np.ndarray,
) -> Dict[str, float]:
    """Compute SAD and MSE strictly inside the unknown region (trimap == 128).

    Args:
        alpha_pred: Predicted alpha matte in [0, 1], shape (H, W).
        alpha_gt: Ground-truth alpha matte in [0, 1], shape (H, W).
        trimap: Uint8 trimap (0 = BG, 128 = unknown, 255 = FG), shape (H, W).

    Returns:
        Dict containing unknown pixel count, SAD, SAD/1000, and MSE.
    """
    unknown = (trimap > 5) & (trimap < 250)
    if not np.any(unknown):
        unknown = np.ones_like(trimap, dtype=bool)

    diff = alpha_pred[unknown].astype(np.float64) - alpha_gt[unknown].astype(np.float64)
    sad = float(np.sum(np.abs(diff)))
    mse = float(np.mean(diff ** 2))
    return {
        "unknown_pixels": int(unknown.sum()),
        "SAD": sad,
        "SAD_x1e3": sad / 1000.0,
        "MSE": mse,
    }


def compute_composite_metrics(
    comp_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    roi_box: Optional[tuple] = None,
) -> Dict[str, float]:
    """Compute PSNR, SSIM, and LPIPS between composited RGB image and real GT photo.

    Args:
        comp_rgb: Float32 RGB composite in [0, 1], shape (H, W, 3).
        gt_rgb: Float32 RGB ground-truth photo in [0, 1], shape (H, W, 3).
        roi_box: Optional (x0, y0, x1, y1) pixel box to also evaluate around object.
    """
    import torch

    comp = np.clip(comp_rgb, 0.0, 1.0).astype(np.float32)
    gt = np.clip(gt_rgb, 0.0, 1.0).astype(np.float32)

    def _eval_pair(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
        psnr = float(peak_signal_noise_ratio(b, a, data_range=1.0))
        ssim = float(structural_similarity(b, a, data_range=1.0, channel_axis=-1))
        model = _get_lpips_model()
        ta = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        tb = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        with torch.no_grad():
            lp = float(model(ta, tb).item())
        return {"PSNR": psnr, "SSIM": ssim, "LPIPS": lp}

    res = _eval_pair(comp, gt)
    if roi_box is not None:
        x0, y0, x1, y1 = roi_box
        roi_res = _eval_pair(comp[y0:y1, x0:x1], gt[y0:y1, x0:x1])
        res["PSNR_roi"] = roi_res["PSNR"]
        res["SSIM_roi"] = roi_res["SSIM"]
        res["LPIPS_roi"] = roi_res["LPIPS"]
    return res
