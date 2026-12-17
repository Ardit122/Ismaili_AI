"""
Prepare 20 NYU Depth V2 samples using a Parquet-based Hugging Face copy.

Why this script replaces the previous one:
- The previous repository (sayakpaul/nyu_depth_v2) relies on a legacy
  dataset-loading Python script. New `datasets` versions no longer execute
  those repository scripts.
- This script uses a Parquet-based mirror, so no custom dataset script runs.

Source: dronefreak/NYUv2 (unofficial redistribution of NYU Depth V2).
Dataset card states:
- test split: 654 images; train split: 795 images
- `depth` and `raw_depth` are 16-bit PNG values in millimetres
- divide depth values by 1000 to obtain metres

IMPORTANT:
- This mirror says the original NYU authors did not specify a license.
  Use for educational/research evaluation with proper attribution and check
  original terms before redistributing any data.
- Depth maps are per-pixel camera-to-surface distances, not wall width/height.
  Wall dimensions require intrinsics, a wall mask/plane and 3D back-projection.
"""

from pathlib import Path
from io import BytesIO
import csv
import numpy as np
from PIL import Image as PILImage
from datasets import load_dataset

ROOT = Path("algorithm_tests") / "data" / "nyu_depth_v2"
RGB_DIR = ROOT / "rgb"
DEPTH_MM_DIR = ROOT / "depth_mm"
DEPTH_M_DIR = ROOT / "depth_m"
RAW_DEPTH_MM_DIR = ROOT / "raw_depth_mm"
RAW_DEPTH_M_DIR = ROOT / "raw_depth_m"

SAMPLE_COUNT = 20
TEST_SPLIT_COUNT = 654

for folder in (
    RGB_DIR, DEPTH_MM_DIR, DEPTH_M_DIR,
    RAW_DEPTH_MM_DIR, RAW_DEPTH_M_DIR
):
    folder.mkdir(parents=True, exist_ok=True)


def as_pil(value):
    """Accept either a decoded PIL image or a Hugging Face image dictionary."""
    if isinstance(value, PILImage.Image):
        return value
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return PILImage.open(BytesIO(value["bytes"]))
        if value.get("path"):
            return PILImage.open(value["path"])
    raise TypeError(f"Unsupported image value: {type(value)}")


def decode_depth_mm(value, label):
    image = as_pil(value)
    arr = np.asarray(image)

    if arr.ndim == 3:
        raise RuntimeError(f"{label}: expected a single-channel depth image, got {arr.shape}")

    # The source card specifies uint16 PNG values in millimetres.
    # Some PIL decoders expose 16-bit PNG as int32; values are still preserved.
    if arr.dtype.kind not in ("u", "i"):
        raise RuntimeError(
            f"{label}: expected integer millimetre values, got {arr.dtype}"
        )

    arr64 = arr.astype(np.int64, copy=False)
    valid = arr64 > 0
    if int(valid.sum()) < 100:
        raise RuntimeError(f"{label}: fewer than 100 valid depth pixels")

    vals = arr64[valid]
    if int(vals.max()) > 20000:
        raise RuntimeError(
            f"{label}: depth max {int(vals.max())} is outside expected mm range"
        )
    if int(np.median(vals)) < 100 or int(np.median(vals)) > 15000:
        raise RuntimeError(
            f"{label}: median {float(np.median(vals))} does not look like mm"
        )

    return arr64.astype(np.uint16), valid


# Use test split (654 examples), matching the documented NYU Eigen test split.
# The Parquet repository is script-free, compatible with current `datasets`.
print("Loading Parquet-based NYU Depth V2 test split...")
print("Source: dronefreak/NYUv2 (unofficial mirror)")
ds = load_dataset(
    "dronefreak/NYUv2",
    split="test",
    streaming=True
)

target_indices = {
    round(i * (TEST_SPLIT_COUNT - 1) / (SAMPLE_COUNT - 1))
    for i in range(SAMPLE_COUNT)
}

rows = []
saved = 0

for index, row in enumerate(ds):
    if index not in target_indices:
        continue

    rgb = as_pil(row["image"]).convert("RGB")
    depth_mm, valid = decode_depth_mm(row["depth"], f"sample {index} depth")
    raw_depth_mm, raw_valid = decode_depth_mm(
        row["raw_depth"], f"sample {index} raw_depth"
    )

    sample_id = f"nyu_test_{index:04d}"

    rgb_name = f"{sample_id}.jpg"
    depth_mm_name = f"{sample_id}_depth_mm.png"
    depth_m_name = f"{sample_id}_depth_m.npy"
    raw_mm_name = f"{sample_id}_raw_depth_mm.png"
    raw_m_name = f"{sample_id}_raw_depth_m.npy"

    rgb.save(RGB_DIR / rgb_name, quality=95)

    PILImage.fromarray(depth_mm).save(DEPTH_MM_DIR / depth_mm_name)
    depth_m = depth_mm.astype(np.float32) / 1000.0
    np.save(DEPTH_M_DIR / depth_m_name, depth_m)

    PILImage.fromarray(raw_depth_mm).save(RAW_DEPTH_MM_DIR / raw_mm_name)
    raw_depth_m = raw_depth_mm.astype(np.float32) / 1000.0
    np.save(RAW_DEPTH_M_DIR / raw_m_name, raw_depth_m)

    valid_values_m = depth_m[valid]
    raw_valid_values_m = raw_depth_m[raw_valid]

    scene = row.get("scene", "")
    scene_type = row.get("scene_type", "")
    source_index = row.get("index", index)

    rows.append({
        "sample_id": sample_id,
        "split": "test",
        "stream_index": index,
        "source_index": source_index,
        "scene": scene,
        "scene_type": scene_type,
        "rgb_file": f"rgb/{rgb_name}",
        "depth_mm_file": f"depth_mm/{depth_mm_name}",
        "depth_m_npy_file": f"depth_m/{depth_m_name}",
        "raw_depth_mm_file": f"raw_depth_mm/{raw_mm_name}",
        "raw_depth_m_npy_file": f"raw_depth_m/{raw_m_name}",
        "rgb_width": rgb.width,
        "rgb_height": rgb.height,
        "depth_width": int(depth_mm.shape[1]),
        "depth_height": int(depth_mm.shape[0]),
        "depth_unit": "metres (converted from source uint16 millimetres)",
        "depth_min_m": float(valid_values_m.min()),
        "depth_median_m": float(np.median(valid_values_m)),
        "depth_max_m": float(valid_values_m.max()),
        "raw_depth_valid_pixels": int(raw_valid.sum()),
        "raw_depth_median_m": float(np.median(raw_valid_values_m)),
    })

    saved += 1
    print(
        f"[{saved}/{SAMPLE_COUNT}] {sample_id} | "
        f"scene={scene} | median depth={np.median(valid_values_m):.3f} m"
    )

    if saved == SAMPLE_COUNT:
        break

if saved != SAMPLE_COUNT:
    raise RuntimeError(
        f"Expected {SAMPLE_COUNT} samples but saved {saved}. "
        "Check the dataset split or download."
    )

metadata_path = ROOT / "metadata.csv"
with metadata_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print("\nSUCCESS: 20 RGB-D samples prepared.")
print(f"RGB images:      {RGB_DIR.resolve()}")
print(f"Depth in mm:     {DEPTH_MM_DIR.resolve()}")
print(f"Depth in metres: {DEPTH_M_DIR.resolve()}")
print(f"Raw depth in mm: {RAW_DEPTH_MM_DIR.resolve()}")
print(f"Raw depth metres:{RAW_DEPTH_M_DIR.resolve()}")
print(f"Metadata:        {metadata_path.resolve()}")
print("\nDepth values were converted from millimetres to metres (divide by 1000).")
print("Reminder: depth is camera-to-surface distance per pixel, not wall width/height.")
