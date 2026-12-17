
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation
)

MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

ROOT = Path("algorithm_tests/data/nyu_depth_v2")
IMAGE_DIR = ROOT / "rgb"
OUTPUT_DIR = ROOT / "depth_anything_results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading Depth Anything V2 Metric Indoor Small...")
print("Device: CPU")

processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)

model.eval()

# Testojme fillimisht nje fotografi
image_path = sorted(IMAGE_DIR.glob("*.jpg"))[0]

print(f"\nTesting image: {image_path.name}")

image = Image.open(image_path).convert("RGB")

inputs = processor(images=image, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)

# Rikthejme hartën ne rezolucionin origjinal
processed = processor.post_process_depth_estimation(
    outputs,
    target_sizes=[(image.height, image.width)]
)

predicted_depth = (
    processed[0]["predicted_depth"]
    .cpu()
    .numpy()
    .astype(np.float32)
)

# Kontrollojme vlerat
valid = np.isfinite(predicted_depth) & (predicted_depth > 0)

if not valid.any():
    raise RuntimeError("No valid depth predictions!")

values = predicted_depth[valid]

# Ruajme vlerat origjinale metrike
np.save(
    OUTPUT_DIR / "first_prediction.npy",
    predicted_depth
)

# Krijojme nje pamje vetem per vizualizim
low, high = np.percentile(values, [2, 98])

visual = np.zeros(predicted_depth.shape, dtype=np.uint8)

if high > low:
    visual[valid] = np.clip(
        (predicted_depth[valid] - low) /
        (high - low) * 255,
        0, 255
    ).astype(np.uint8)

Image.fromarray(visual).save(
    OUTPUT_DIR / "first_prediction.png"
)

print("\nDEPTH ANYTHING TEST COMPLETED")
print("--------------------------------")
print("Image:", image_path.name)
print("Resolution:", image.size)
print(f"Minimum depth: {values.min():.3f} m")
print(f"Median depth: {np.median(values):.3f} m")
print(f"Maximum depth: {values.max():.3f} m")
print("Valid pixels:", len(values))
print("Saved prediction:", OUTPUT_DIR.resolve())
