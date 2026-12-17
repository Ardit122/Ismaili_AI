
from pathlib import Path
import csv
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation
)

MODEL_ID = (
    "depth-anything/"
    "Depth-Anything-V2-Metric-Indoor-Small-hf"
)

ROOT = Path("algorithm_tests/data/nyu_depth_v2")
OUTPUT = ROOT / "depth_anything_results"

OUTPUT.mkdir(parents=True, exist_ok=True)

MIN_DEPTH = 0.001
MAX_DEPTH = 10.0

# Standard NYU Eigen crop
CROP = np.zeros((480, 640), dtype=bool)
CROP[45:471, 41:601] = True

with open(ROOT / "metadata.csv", encoding="utf-8") as f:
    samples = list(csv.DictReader(f))

print("Loading Depth Anything V2...")
print("Evaluation: NYU Depth V2")
print("Device: CPU")

processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)
model.eval()

standard_predictions = []
standard_ground_truth = []

raw_predictions = []
raw_ground_truth = []

results = []


def calculate_metrics(pred, gt, mask):

    p = pred[mask]
    g = gt[mask]

    if len(g) == 0:
        raise ValueError("No valid ground-truth pixels!")

    p = np.clip(p, MIN_DEPTH, MAX_DEPTH)

    error = p - g

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))
    abs_rel = np.mean(np.abs(error) / g)

    ratio = np.maximum(p / g, g / p)
    delta1 = np.mean(ratio < 1.25)

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "AbsRel": float(abs_rel),
        "Delta1": float(delta1),
        "Pixels": int(len(g))
    }, p, g


for i, sample in enumerate(samples, 1):

    sample_id = sample["sample_id"]

    image_path = ROOT / sample["rgb_file"]
    filled_path = ROOT / sample["depth_m_npy_file"]
    raw_path = ROOT / sample["raw_depth_m_npy_file"]

    image = Image.open(image_path).convert("RGB")

    filled_gt = np.load(filled_path)
    raw_gt = np.load(raw_path)

    if filled_gt.shape != CROP.shape:
        raise ValueError(f"{sample_id}: unexpected image dimensions")

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)

        prediction_tensor = F.interpolate(
            outputs.predicted_depth.unsqueeze(1),
            size=(image.height, image.width),
            mode="bicubic",
            align_corners=False
        )

    prediction = (
        prediction_tensor.squeeze()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    if not np.isfinite(prediction).all():
        raise ValueError(f"{sample_id}: invalid predictions")

    if prediction.shape != filled_gt.shape:
        raise ValueError(f"{sample_id}: prediction dimensions differ")

    np.save(
        OUTPUT / f"{sample_id}_prediction.npy",
        prediction
    )

    # Primary evaluation: filled NYU depth
    filled_mask = (
        CROP
        & np.isfinite(filled_gt)
        & (filled_gt > MIN_DEPTH)
        & (filled_gt <= MAX_DEPTH)
    )

    filled_metrics, p, g = calculate_metrics(
        prediction, filled_gt, filled_mask
    )

    standard_predictions.append(p)
    standard_ground_truth.append(g)

    # Secondary evaluation: raw Kinect measurements
    raw_mask = (
        CROP
        & np.isfinite(raw_gt)
        & (raw_gt > MIN_DEPTH)
        & (raw_gt <= MAX_DEPTH)
    )

    raw_metrics, raw_p, raw_g = calculate_metrics(
        prediction, raw_gt, raw_mask
    )

    raw_predictions.append(raw_p)
    raw_ground_truth.append(raw_g)

    results.append({
        "sample_id": sample_id,
        "Filled_MAE_m": filled_metrics["MAE"],
        "Filled_RMSE_m": filled_metrics["RMSE"],
        "Filled_AbsRel": filled_metrics["AbsRel"],
        "Filled_Delta1": filled_metrics["Delta1"],
        "Filled_Valid_Pixels": filled_metrics["Pixels"],
        "Raw_MAE_m": raw_metrics["MAE"],
        "Raw_RMSE_m": raw_metrics["RMSE"],
        "Raw_AbsRel": raw_metrics["AbsRel"],
        "Raw_Delta1": raw_metrics["Delta1"],
        "Raw_Valid_Pixels": raw_metrics["Pixels"]
    })

    print(
        f"[{i}/{len(samples)}] {sample_id} | "
        f"MAE: {filled_metrics['MAE']:.3f} m | "
        f"AbsRel: {filled_metrics['AbsRel']:.3f}"
    )


def aggregate_metrics(predictions, ground_truth):

    p = np.concatenate(predictions)
    g = np.concatenate(ground_truth)

    error = p - g

    return {
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "AbsRel": np.mean(np.abs(error) / g),
        "Delta1": np.mean(
            np.maximum(p / g, g / p) < 1.25
        ),
        "Pixels": len(g)
    }


filled_final = aggregate_metrics(
    standard_predictions,
    standard_ground_truth
)

raw_final = aggregate_metrics(
    raw_predictions,
    raw_ground_truth
)

csv_path = OUTPUT / "corrected_evaluation_results.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


print("\n========== FINAL EVALUATION ==========")

print("\nFILLED NYU DEPTH - PRIMARY")

for key, value in filled_final.items():
    print(f"{key}: {value}")

print("\nRAW KINECT DEPTH - SECONDARY")

for key, value in raw_final.items():
    print(f"{key}: {value}")

print("\nResults saved:", csv_path.resolve())
print("Evaluation completed successfully!")
