
from pathlib import Path
import csv
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("algorithm_tests") / "data" / "nyu_depth_v2"

RGB_DIR = ROOT / "rgb"
DEPTH_DIR = ROOT / "depth_m"
META = ROOT / "metadata.csv"

OUTPUT = ROOT / "preview_contact_sheet.jpg"

# Kontrollo metadata
if not META.exists():
    raise FileNotFoundError("metadata.csv nuk u gjet!")

with META.open("r", encoding="utf-8") as f:
    samples = list(csv.DictReader(f))

if len(samples) != 20:
    raise ValueError(f"U priten 20 mostra, u gjeten {len(samples)}")

# Krijo fletën përmbledhëse
width = 640
height = 240
label_height = 35
cell_height = height + label_height

sheet = Image.new(
    "RGB",
    (width, 10 * cell_height),
    "white"
)

draw = ImageDraw.Draw(sheet)

for i, sample in enumerate(samples):

    sample_id = sample["sample_id"]

    rgb_path = ROOT / sample["rgb_file"]
    depth_path = ROOT / sample["depth_m_npy_file"]

    if not rgb_path.exists():
        raise FileNotFoundError(rgb_path)

    if not depth_path.exists():
        raise FileNotFoundError(depth_path)

    # Hap fotografinë RGB
    rgb = Image.open(rgb_path).convert("RGB")

    # Hap hartën e thellësisë
    depth = np.load(depth_path)

    if depth.dtype != np.float32:
        raise ValueError(f"{sample_id}: formati nuk eshte float32")

    if depth.shape != (
        int(sample["depth_height"]),
        int(sample["depth_width"])
    ):
        raise ValueError(f"{sample_id}: dimensionet nuk perputhen")

    valid = np.isfinite(depth) & (depth > 0)

    if not valid.any():
        raise ValueError(f"{sample_id}: nuk ka depth values")

    # Normalizimi bëhet vetëm për shfaqje
    values = depth[valid]
    low, high = np.percentile(values, [2, 98])

    preview = np.zeros(depth.shape, dtype=np.uint8)

    if high > low:
        preview[valid] = np.clip(
            (depth[valid] - low) /
            (high - low) * 255,
            0, 255
        ).astype(np.uint8)

    depth_image = Image.fromarray(preview).convert("RGB")

    # Ndrysho madhësinë për prezantim
    rgb.thumbnail((320, 240))
    depth_image.thumbnail((320, 240))

    y = i * cell_height

    sheet.paste(rgb, (0, y))
    sheet.paste(depth_image, (320, y))

    label = (
        f"{sample_id} | "
        f"Median depth: {float(sample['depth_median_m']):.2f} m"
    )

    draw.text(
        (5, y + height + 5),
        label,
        fill="black"
    )

    print(f"Kontrolluar: {sample_id}")

# Ruaj rezultatin
sheet.save(OUTPUT, quality=90)

print("\n-----------------------------")
print("DATASET VERIFICATION PASSED")
print("-----------------------------")
print(f"Fotografi te kontrolluara: {len(samples)}")
print(f"Rezultati: {OUTPUT}")
