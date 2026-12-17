
from pathlib import Path
import csv
import numpy as np

CSV_PATH = Path(
    "algorithm_tests/data/nyu_depth_v2/"
    "depth_anything_results/"
    "corrected_evaluation_results.csv"
)

with open(CSV_PATH, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

print("DEPTH ANYTHING V2")
print("PER-IMAGE AVERAGE RESULTS")
print("-----------------------------")
print("Images:", len(rows))

for prefix in ["Filled", "Raw"]:

    print(f"\n{prefix} NYU DEPTH")

    for metric in ["MAE_m", "RMSE_m", "AbsRel", "Delta1"]:

        column = f"{prefix}_{metric}"

        values = [
            float(row[column])
            for row in rows
        ]

        print(
            f"{metric}: {np.mean(values):.4f}"
        )
