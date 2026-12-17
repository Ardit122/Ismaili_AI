
import json
import numpy as np
from pathlib import Path

ROOT = Path(
    "algorithm_tests/data/structured3d/"
    "downloads/scene_00000/scene_00000"
)

with open(ROOT / "annotation_3d.json", encoding="utf-8") as f:
    data = json.load(f)

planes = data["planes"]
lines = data["lines"]
junctions = data["junctions"]

PL = np.asarray(data["planeLineMatrix"])
LJ = np.asarray(data["lineJunctionMatrix"])

# Verify matrix dimensions

if PL.shape == (len(planes), len(lines)):
    pass
elif PL.shape == (len(lines), len(planes)):
    PL = PL.T
else:
    raise ValueError(f"Unexpected PL shape: {PL.shape}")

if LJ.shape == (len(lines), len(junctions)):
    pass
elif LJ.shape == (len(junctions), len(lines)):
    LJ = LJ.T
else:
    raise ValueError(f"Unexpected LJ shape: {LJ.shape}")

print("=" * 60)
print("ISMAILI AI - GROUND TRUTH TOPOLOGY")
print("=" * 60)

print("Planes:", len(planes))
print("Lines:", len(lines))
print("Junctions:", len(junctions))

# RANSAC candidate matches from previous comparison

target_ids = [22, 34, 44, 72, 21, 11, 25, 8, 36]

for plane_id in target_ids:

    index = next(
        (i for i, p in enumerate(planes)
         if p["ID"] == plane_id),
        None
    )

    if index is None:
        continue

    line_ids = np.flatnonzero(PL[index])

    junction_ids = set()

    for line_id in line_ids:
        connected = np.flatnonzero(LJ[line_id])
        junction_ids.update(connected.tolist())

    junction_ids = sorted(junction_ids)

    coordinates = np.array([
        junctions[j]["coordinate"]
        for j in junction_ids
    ], dtype=float)

    print("\n" + "-" * 45)
    print("GROUND TRUTH PLANE:", plane_id)
    print("Type:", planes[index]["type"])
    print("Connected lines:", len(line_ids))
    print("Connected junctions:", len(junction_ids))

    if len(coordinates):

        coordinates_m = coordinates / 1000.0

        for axis, name in enumerate(["X", "Y", "Z"]):

            print(
                f"{name}: "
                f"{coordinates_m[:, axis].min():.3f} m "
                f"to {coordinates_m[:, axis].max():.3f} m"
            )

    labels = [
        s["type"]
        for s in data["semantics"]
        if plane_id in s.get("planeID", [])
    ]

    print("Semantic labels:", labels)

print("\nTOPOLOGY INSPECTION COMPLETED")
