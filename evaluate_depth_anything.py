
from pathlib import Path
import csv
import numpy as np
import torch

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

with open(ROOT / "metadata.csv", encoding="utf-8") as f:
    samples = list(csv.DictReader(f))

print("Loading Depth Anything V2...")

processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)
model.eval()

results = []

for i, sample in enumerate(samples, 1):

    sample_id = sample["sample_id"]

    image_path = ROOT / sample["rgb_file"]
    gt_path = ROOT / sample["depth_m_npy_file"]

    image = Image.open(image_path).convert("RGB")
    ground_truth = np.load(gt_path)

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)

    processed = processor.post_process_depth_estimation(
        outputs,
        target_sizes=[(image.height, image.width)]
    )

    prediction = (
        processed[0]["predicted_depth"]
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    if prediction.shape != ground_truth.shape:
        raise ValueError(
            f"{sample_id}: dimension mismatch"
        )

    mask = (
        np.isfinite(prediction)
        & np.isfinite(ground_truth)
        & (prediction > 0)
        & (ground_truth > 0)
    )

    pred = prediction[mask]
    gt = ground_truth[mask]

    error = pred - gt

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))
    abs_rel = np.mean(np.abs(error) / gt)

    median_pred = np.median(pred)
    median_gt = np.median(gt)

    np.save(
        OUTPUT / f"{sample_id}_prediction.npy",
        prediction
    )

    results.append({
        "sample_id": sample_id,
        "MAE_m": float(mae),
        "RMSE_m": float(rmse),
        "AbsRel": float(abs_rel),
        "Predicted_median_m": float(median_pred),
        "Actual_median_m": float(median_gt),
        "Median_difference_m": float(median_pred - median_gt),
        "Valid_pixels": int(mask.sum())
    })

    print(
        f"[{i}/20] {sample_id} | "
        f"MAE: {mae:.3f} m | "
        f"RMSE: {rmse:.3f} m | "
        f"AbsRel: {abs_rel:.3f}"
    )

# Ruaj tabelen
csv_path = OUTPUT / "evaluation_results.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

# Mesataret
print("\n========== FINAL RESULTS ==========")

print(
    "Average MAE:",
    round(np.mean([r["MAE_m"] for r in results]), 4),
    "m"
)

print(
    "Average RMSE:",
    round(np.mean([r["RMSE_m"] for r in results]), 4),
    "m"
)

print(
    "Average AbsRel:",
    round(np.mean([r["AbsRel"] for r in results]), 4)
)

print("\nResults saved:", csv_path.resolve())
print("Evaluation completed successfully.")
