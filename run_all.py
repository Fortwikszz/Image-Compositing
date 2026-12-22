"""Reproducible entry point for Tugas CPMK 4 — Track M (NRP 5054241017).

Usage:
  1) Reproduce all tables, grids, mattes, ablations, and blind study sheets from data/raw/:
       python run_all.py

  2) Live demo on unseen lecturer image + mask/trimap + background:
       python run_all.py --demo --fg path/to/fg.jpg --mask path/to/trimap_or_mask.png --bg path/to/bg.jpg
       (Optional tunable parameters: --eps, --feather, --harm-strength, --fg-erode, --bg-dilate,
        --cx, --cy, --scale, --angle)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline import run_full_experiment, run_live_demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track M (NRP ...017): Closed-Form Matting, Alpha Feathering vs. Poisson NORMAL_CLONE, Lab Harmonization"
    )
    parser.add_argument("--demo", action="store_true", help="Run live demo mode on unseen FG/mask/BG paths")
    parser.add_argument("--fg", type=str, help="[Demo] Path to unseen foreground image")
    parser.add_argument("--mask", type=str, help="[Demo] Path to unseen 3-level trimap or binary mask")
    parser.add_argument("--bg", type=str, help="[Demo] Path to unseen target background image")
    parser.add_argument("--out", type=str, default="outputs/live_demo", help="[Demo] Output directory")

    # Tunable algorithm parameters (also used for live-demo parameter modification!)
    parser.add_argument("--eps", type=float, default=1e-6, help="Closed-form matting regularization epsilon")
    parser.add_argument("--feather", type=int, default=3, help="Alpha blending Gaussian feather radius (px)")
    parser.add_argument("--harm-strength", type=float, default=1.0, help="Lab harmonization strength in [0, 1]")
    parser.add_argument("--fg-erode", type=int, default=8, help="[Demo] FG erosion if input is a binary mask")
    parser.add_argument("--bg-dilate", type=int, default=14, help="[Demo] BG dilation if input is a binary mask")
    parser.add_argument("--cx", type=float, default=0.5, help="[Demo] Normalized placement center X in [0, 1]")
    parser.add_argument("--cy", type=float, default=0.65, help="[Demo] Normalized placement center Y in [0, 1]")
    parser.add_argument("--scale", type=float, default=0.35, help="[Demo] Object width relative to BG width")
    parser.add_argument("--angle", type=float, default=0.0, help="[Demo] Counter-clockwise rotation (degrees)")
    parser.add_argument("--force-trimaps", action="store_true", help="Regenerate trimaps and 200x200 GT crops")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.demo:
        if not (args.fg and args.mask and args.bg):
            raise SystemExit("Live demo requires --fg, --mask, and --bg paths.")
        run_live_demo(
            fg_path=Path(args.fg),
            mask_or_trimap_path=Path(args.mask),
            bg_path=Path(args.bg),
            out_dir=Path(args.out),
            eps=args.eps,
            feather_radius=args.feather,
            harm_strength=args.harm_strength,
            fg_erode=args.fg_erode,
            bg_dilate=args.bg_dilate,
            center_x=args.cx,
            center_y=args.cy,
            scale=args.scale,
            angle_deg=args.angle,
        )
        return

    print("=== Running Full Track M Pipeline (NRP 5054241017) ===")
    res = run_full_experiment(
        eps=args.eps,
        feather_radius=args.feather,
        harm_strength=args.harm_strength,
        force_trimaps=args.force_trimaps,
    )
    print(f"\nCompleted in {res['total_time_s']:.2f}s.\n")
    print("--- Matte SAD & MSE (200x200 Unknown Region) ---")
    print(res["df_matte"].to_string(index=False))
    print("\n--- Ground-Truth Composite Metrics (Pair 1: FreshCare Inhaler vs 114113) ---")
    print(res["df_gt"].to_string(index=False))
    print("\n--- CIE Lab Color Statistics (Before vs. After Harmonization) ---")
    print(res["df_lab"][["pair", "lighting_mismatch", "delta_E_before", "delta_E_after", "diff_mu_L_before", "diff_mu_L_after"]].to_string(index=False))
    print("\nAll figures, tables, ablations, and blind user-study sheets saved to outputs/.")


if __name__ == "__main__":
    main()
