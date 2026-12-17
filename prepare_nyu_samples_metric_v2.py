"""
Prepare 20 NYU Depth V2 RGB + metric-depth samples for Ismaili AI.

The depth maps are kept as float32 TIFF and NPY files. They are NOT
converted to 8-bit PNG/JPEG, because that would lose metric precision.

Dataset facts:
- NYU Depth V2 official page: 1,449 aligned RGB/depth labeled pairs.
- Official `depths` and `rawDepths` arrays are in meters.
- Hugging Face Datasets documents the depth_map as float32 TIFF and supports
  Image(mode="F") decoding.

The script includes a plausibility check. If the depth values do not look
like metric indoor depths, it stops instead of silently saving bad data.

Important: per-pixel depth is camera-to-surface distance. It is not itself
the wall's width or height. We need camera intrinsics and wall-plane
selection/back-projection to calculate those dimensions.
"""

from pathlib import Path
import csv
import numpy as np
from datasets import load_dataset, Image as HFImage

ROOT = Path("algorithm_tests") / "data" / "nyu_depth_v2"
RGB_DIR = ROOT / "rgb"
DEPTH_TIFF_DIR = ROOT / "depth_tiff"
DEPTH_NPY_DIR = ROOT / "depth_npy"

SAMPLE_COUNT = 20
VALIDATION_COUNT = 654

for folder in (RGB_DIR, DEPTH_TIFF_DIR, DEPTH_NPY_DIR):
    folder.mkdir(parents=True, exist_ok=True)

target_indices = {
    round(i * (VALIDATION_COUNT - 1) / (SAMPLE_COUNT - 1))
    for i in range(SAMPLE_COUNT)
}

print("Loading NYU Depth V2 validation split...")
print("Depth decoding mode: float32 (F)")
dataset = load_dataset(
    "sayakpaul/nyu_depth_v2",
    split="validation",
    streaming=True
)
dataset = dataset.cast_column("depth_map", HFImage(mode="F"))

rows = []
saved = 0

for index, sample in enumerate(dataset):
    if index not in target_indices:
        continue

    rgb = sample["image"].convert("RGB")
    depth_image = sample["depth_map"]
    depth = np.asarray(depth_image, dtype=np.float32)

    if depth.ndim != 2:
        raise RuntimeError(f"Sample {index}: expected 2D depth map, got {depth.shape}")

    valid = np.isfinite(depth) & (depth > 0)
    if int(valid.sum()) < 100:
        raise RuntimeError(f"Sample {index}: too few valid depth pixels.")

    valid_values = depth[valid]
    depth_min = float(valid_values.min())
    depth_median = float(np.median(valid_values))
    depth_max = float(valid_values.max())

    # NYU indoor depths are metric values in meters. A max value of 255,
    # 1000, etc. would indicate an encoding problem, not meters.
    if depth_max > 20.0 or depth_median <= 0.0:
        raise RuntimeError(
            f"Sample {index}: depth range does not look like meters "
            f"(min={depth_min:.4f}, median={depth_median:.4f}, "
            f"max={depth_max:.4f}). Stopping to avoid invalid ground truth."
        )

    sample_id = f"nyu_{index:04d}"
    rgb_name = f"{sample_id}.jpg"
    tiff_name = f"{sample_id}_depth.tiff"
    npy_name = f"{sample_id}_depth.npy"

    rgb.save(RGB_DIR / rgb_name, quality=95)
    depth_image.save(DEPTH_TIFF_DIR / tiff_name, format="TIFF")
    np.save(DEPTH_NPY_DIR / npy_name, depth.astype(np.float32))

    rows.append({
        "sample_id": sample_id,
        "source_split": "validation",
        "source_index": index,
        "rgb_file": f"rgb/{rgb_name}",
        "depth_tiff_file": f"depth_tiff/{tiff_name}",
        "depth_npy_file": f"depth_npy/{npy_name}",
        "rgb_width": rgb.width,
        "rgb_height": rgb.height,
        "depth_width": depth.shape[1],
        "depth_height": depth.shape[0],
        "depth_dtype": str(depth.dtype),
        "depth_mode": getattr(depth_image, "mode", "unknown"),
        "depth_unit": "meters (verified plausibility range; NYU official unit)",
        "valid_pixels": int(valid.sum()),
        "depth_min_m": depth_min,
        "depth_median_m": depth_median,
        "depth_max_m": depth_max,
    })

    saved += 1
    print(
        f"[{saved}/{SAMPLE_COUNT}] {sample_id}: "
        f"depth min/median/max = {depth_min:.3f}/"
        f"{depth_median:.3f}/{depth_max:.3f} m"
    )

    if saved == SAMPLE_COUNT:
        break

if saved != SAMPLE_COUNT:
    raise RuntimeError(
        f"Expected {SAMPLE_COUNT} samples, but saved {saved}. "
        "Check the validation split and dataset access."
    )

metadata_path = ROOT / "metadata.csv"
with metadata_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print("\nSUCCESS: metric-preserving sample prepared.")
print(f"RGB images:  {RGB_DIR.resolve()}")
print(f"Depth TIFF:  {DEPTH_TIFF_DIR.resolve()}")
print(f"Depth NPY:   {DEPTH_NPY_DIR.resolve()}")
print(f"Metadata:    {metadata_path.resolve()}")
print("\nReminder: depth maps are per-pixel camera-to-surface distances.")
print("They are not wall width/height labels. Next: camera intrinsics +")
print("wall-plane selection + 3D back-projection.")
