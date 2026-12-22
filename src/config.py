"""Central deterministic configuration for Track M (NRP 5054241017)."""

from __future__ import annotations

from pathlib import Path

SEED = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
TRIMAP_DIR = ROOT_DIR / "data" / "trimaps"
GT_CROP_DIR = ROOT_DIR / "data" / "gt_crops"
OUT_DIR = ROOT_DIR / "outputs"

# Working resolution cap (preserves 3:4 / cropped aspect ratio, fast & crisp)
FG_MAX_DIM = 640
BG_MAX_DIM = 900

# Normalized crop boxes (x0, y0, x1, y1) on EXIF-transposed raw images
# Crops remove the bottom NRP paper strip and top distractors while keeping data/raw/ untouched.
FOREGROUNDS = {
    "inhaler": {
        "file": "20261221_204611.jpg",
        "crop": (0.24, 0.28, 0.72, 0.62),
        "edge_type": "sharp",
        "lighting": "indoor_night",
        "fg_erode": 8,
        "bg_dilate": 14,
        "desc": "FreshCare Sakura inhaler (sharp edge, GT reference object)",
    },
    "koala": {
        "file": "20261221_204549.jpg",
        "crop": (0.28, 0.32, 0.74, 0.63),
        "edge_type": "fine_fur",
        "lighting": "indoor_night",
        "fg_erode": 10,
        "bg_dilate": 20,
        "desc": "Fluffy koala plushie keychain (fine fur edge #1)",
    },
    "cat_ears": {
        "file": "20261221_204518.jpg",
        "crop": (0.04, 0.25, 0.96, 0.69),
        "edge_type": "fine_fur",
        "lighting": "indoor_night",
        "fg_erode": 6,
        "bg_dilate": 18,
        "desc": "Fluffy cat-ear headband with ribbons (fine fur + thin ribbon edge #2)",
    },
    "backpack": {
        "file": "20261221_204438.jpg",
        "crop": (0.14, 0.17, 0.86, 0.63),
        "edge_type": "sharp",
        "lighting": "indoor_night",
        "fg_erode": 8,
        "bg_dilate": 16,
        "desc": "Black backpack with straps (dark object on bright tile)",
    },
    "wallet": {
        "file": "20261221_204627.jpg",
        "crop": (0.22, 0.29, 0.88, 0.63),
        "edge_type": "sharp",
        "lighting": "indoor_night",
        "fg_erode": 8,
        "bg_dilate": 14,
        "desc": "Black leather wallet (sharp edge)",
    },
}

BACKGROUNDS = {
    "desk_gt": {
        "file": "20261220_114120.jpg",
        "crop": (0.0, 0.11, 1.0, 0.59),
        "lighting": "indoor_day",
        "desc": "Empty ITS classroom desk (aligned to real GT reference 114113)",
    },
    "gt_inhaler_real": {
        "file": "20261220_114113.jpg",
        "crop": (0.0, 0.11, 1.0, 0.59),
        "lighting": "indoor_day",
        "desc": "Real ground-truth photo: FreshCare Sakura physically on ITS desk",
    },
    "gazebo": {
        "file": "20261220_101459.jpg",
        "crop": (0.0, 0.08, 1.0, 0.66),
        "lighting": "outdoor_day",
        "desc": "Bright outdoor ITS gazebo seating area (daylight)",
    },
    "classroom": {
        "file": "20261220_101531.jpg",
        "crop": (0.0, 0.15, 1.0, 0.72),
        "lighting": "indoor_day_window",
        "desc": "Sunlit ITS classroom desk and chairs",
    },
    "bench": {
        "file": "20261220_101415.jpg",
        "crop": (0.0, 0.05, 1.0, 0.64),
        "lighting": "indoor_day",
        "desc": "ITS hallway corner with wooden bench",
    },
    "corridor": {
        "file": "20261220_101504.jpg",
        "crop": (0.0, 0.0, 1.0, 0.68),
        "lighting": "outdoor_spill_day",
        "desc": "ITS tiled corridor illuminated by bright outdoor entrance",
    },
}

# Five main compositing experiment pairs covering all required conditions
PAIRS = [
    {
        "id": "pair1_inhaler_gt",
        "fg": "inhaler",
        "bg": "desk_gt",
        "gt_bg": "gt_inhaler_real",
        "center_xy": (0.482, 0.642),
        "scale": 0.175,
        "angle_deg": 4.0,
        "lighting_mismatch": True,
        "zoom_box_norm": (0.34, 0.44, 0.64, 0.86),
        "notes": "Real GT reference pair for PSNR/SSIM/LPIPS (auto-refined to match 114113)",
    },
    {
        "id": "pair2_koala_gazebo",
        "fg": "koala",
        "bg": "gazebo",
        "gt_bg": None,
        "center_xy": (0.41, 0.76),
        "scale": 0.16,
        "angle_deg": 0.0,
        "lighting_mismatch": True,
        "zoom_box_norm": (0.28, 0.56, 0.56, 0.94),
        "notes": "Fine fur edge #1 + strong indoor-night vs. outdoor-daylight mismatch",
    },
    {
        "id": "pair3_cat_ears_classroom",
        "fg": "cat_ears",
        "bg": "classroom",
        "gt_bg": None,
        "center_xy": (0.56, 0.77),
        "scale": 0.34,
        "angle_deg": -8.0,
        "lighting_mismatch": True,
        "zoom_box_norm": (0.34, 0.55, 0.78, 0.96),
        "notes": "Fine fur + thin ribbon edge #2 + indoor-night vs. bright window classroom",
    },
    {
        "id": "pair4_backpack_bench",
        "fg": "backpack",
        "bg": "bench",
        "gt_bg": None,
        "center_xy": (0.46, 0.74),
        "scale": 0.28,
        "angle_deg": 0.0,
        "lighting_mismatch": False,
        "zoom_box_norm": (0.28, 0.50, 0.66, 0.95),
        "notes": "Dark sharp object on warm hallway bench (perspective + floating shadow check)",
    },
    {
        "id": "pair5_wallet_corridor",
        "fg": "wallet",
        "bg": "corridor",
        "gt_bg": None,
        "center_xy": (0.50, 0.68),
        "scale": 0.24,
        "angle_deg": 5.0,
        "lighting_mismatch": True,
        "zoom_box_norm": (0.32, 0.50, 0.68, 0.88),
        "notes": "Sharp dark object on bright outdoor-lit tiled corridor (lighting mismatch)",
    },
]
