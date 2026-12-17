
from pathlib import Path
import json
import csv
import numpy as np

# ==================================================
# ISMAILI AI
# RANSAC vs STRUCTURED3D GROUND TRUTH
# ==================================================

SCENE = Path(
    "algorithm_tests/data/structured3d/"
    "downloads/scene_00000/scene_00000"
)

FRAME = 0
STEP = 4

MAX_PLANES = 8
RANSAC_ITERS = 450
DIST_THRESHOLD = 0.025
MAX_NORMAL_Z = 0.20
MIN_INLIERS = 600

rng = np.random.default_rng(42)

# ==================================================
# 1. LOAD DATA
# ==================================================

depth = np.load(SCENE / "depth.npy")[FRAME]
mask = np.load(SCENE / "valid_mask.npy")[FRAME]

K = np.load(SCENE / "intrinsics.npy")[FRAME]
w2c = np.load(SCENE / "extrinsics.npy")[FRAME]

with open(
    SCENE / "annotation_3d.json",
    encoding="utf-8"
) as f:
    annotation = json.load(f)

print("=" * 65)
print("ISMAILI AI - RANSAC vs GROUND TRUTH")
print("=" * 65)

# ==================================================
# 2. LOAD GROUND TRUTH WALL PLANES
# ==================================================

gt_walls = [
    p for p in annotation["planes"]
    if p["type"] == "wall"
]

# Connect plane IDs with room/window/door semantics

semantic_lookup = {}

for semantic in annotation["semantics"]:

    for plane_id in semantic.get("planeID", []):

        semantic_lookup.setdefault(
            plane_id, []
        ).append(semantic["type"])

print("\nGround Truth wall planes:", len(gt_walls))

# ==================================================
# 3. RECONSTRUCT 3D POINT CLOUD
# ==================================================

H, W = depth.shape

ys, xs = np.mgrid[0:H:STEP, 0:W:STEP]

z = depth[::STEP, ::STEP]

valid = (
    mask[::STEP, ::STEP]
    & np.isfinite(z)
    & (z > 0)
)

x = (
    (xs - K[0, 2])
    * z / K[0, 0]
)

y = (
    (ys - K[1, 2])
    * z / K[1, 1]
)

points_camera = np.stack(
    [x[valid], y[valid], z[valid]],
    axis=1
)

c2w = np.linalg.inv(w2c)

points_h = np.column_stack([
    points_camera,
    np.ones(len(points_camera))
])

points_world = (
    points_h @ c2w.T
)[:, :3]

# Same candidate filtering as previous RANSAC test

candidate_mask = (
    (points_world[:, 2] > 0.10)
    & (points_world[:, 2] < 2.75)
)

remaining = points_world[candidate_mask].copy()

print("Candidate 3D points:", len(remaining))

# ==================================================
# 4. PLANE FUNCTIONS
# ==================================================

def fit_plane_three_points(points):

    p1, p2, p3 = points

    v1 = p2 - p1
    v2 = p3 - p1

    normal = np.cross(v1, v2)

    norm = np.linalg.norm(normal)

    if norm < 1e-8:
        return None

    normal /= norm

    d = -np.dot(normal, p1)

    return np.append(normal, d)


def refine_plane(points):

    center = points.mean(axis=0)

    centered = points - center

    _, _, vh = np.linalg.svd(
        centered,
        full_matrices=False
    )

    normal = vh[-1]

    normal /= np.linalg.norm(normal)

    d = -np.dot(normal, center)

    return np.append(normal, d)


def detect_plane(points):

    best_count = 0
    best_inliers = None
    best_plane = None

    if len(points) < 3:
        return None, None

    for _ in range(RANSAC_ITERS):

        indices = rng.choice(
            len(points),
            3,
            replace=False
        )

        plane = fit_plane_three_points(
            points[indices]
        )

        if plane is None:
            continue

        if abs(plane[2]) > MAX_NORMAL_Z:
            continue

        distances = np.abs(
            points @ plane[:3] + plane[3]
        )

        inliers = distances < DIST_THRESHOLD

        count = int(inliers.sum())

        if count > best_count:

            best_count = count
            best_inliers = inliers
            best_plane = plane

    if best_count < MIN_INLIERS:
        return None, None

    refined = refine_plane(
        points[best_inliers]
    )

    if abs(refined[2]) > MAX_NORMAL_Z:
        return None, None

    distances = np.abs(
        points @ refined[:3] + refined[3]
    )

    refined_inliers = (
        distances < DIST_THRESHOLD
    )

    if refined_inliers.sum() < MIN_INLIERS:
        return None, None

    return refined, refined_inliers


# ==================================================
# 5. MATCH RANSAC PLANES TO GROUND TRUTH
# ==================================================

results = []

for plane_number in range(1, MAX_PLANES + 1):

    print("\n" + "-" * 65)
    print(f"RANSAC PLANE {plane_number}")
    print("-" * 65)

    predicted_plane, inliers = detect_plane(
        remaining
    )

    if predicted_plane is None:

        print("No additional plane found.")
        break

    predicted_points = remaining[inliers]

    pred_normal = predicted_plane[:3]
    pred_normal /= np.linalg.norm(pred_normal)

    print("RANSAC points:", len(predicted_points))

    print("Predicted normal:", pred_normal)

    # Compare against all Ground Truth wall planes

    comparisons = []

    for gt in gt_walls:

        gt_normal = np.asarray(
            gt["normal"],
            dtype=float
        )

        gt_norm = np.linalg.norm(gt_normal)

        gt_normal /= gt_norm

        # Official annotation offsets are in mm.
        # Our reconstructed point cloud is in metres.

        gt_offset = (
            float(gt["offset"]) / 1000.0 / gt_norm
        )

        # Normal direction can be reversed.
        # Use absolute dot product for angle.

        dot = np.clip(
            abs(np.dot(pred_normal, gt_normal)),
            0.0,
            1.0
        )

        angle = np.degrees(
            np.arccos(dot)
        )

        # Point-to-Ground-Truth-plane distance

        distances = np.abs(
            predicted_points @ gt_normal
            + gt_offset
        )

        median_distance = float(
            np.median(distances)
        )

        p90_distance = float(
            np.percentile(distances, 90)
        )

        within_25mm = float(
            np.mean(distances < 0.025) * 100
        )

        # Ranking score: distance plus small angle penalty

        score = (
            median_distance
            + 0.001 * angle
        )

        gt_id = gt["ID"]

        labels = semantic_lookup.get(
            gt_id, []
        )

        comparisons.append({
            "gt_plane_id": gt_id,
            "angle_deg": float(angle),
            "median_distance_m": median_distance,
            "p90_distance_m": p90_distance,
            "within_25mm_percent": within_25mm,
            "score": float(score),
            "semantic_labels": ", ".join(labels)
        })

    comparisons.sort(
        key=lambda item: item["score"]
    )

    # Show three closest reference planes

    print("\nTOP 3 GROUND TRUTH MATCHES")

    for rank, match in enumerate(
        comparisons[:3], 1
    ):

        print(
            f"\nRank {rank} | "
            f"GT Plane ID: {match['gt_plane_id']}"
        )

        print(
            f"Angle difference: "
            f"{match['angle_deg']:.3f} degrees"
        )

        print(
            f"Median distance: "
            f"{match['median_distance_m']*100:.2f} cm"
        )

        print(
            f"90th percentile: "
            f"{match['p90_distance_m']*100:.2f} cm"
        )

        print(
            f"Points within 2.5 cm: "
            f"{match['within_25mm_percent']:.2f}%"
        )

        print(
            "Semantic labels:",
            match["semantic_labels"] or "None"
        )

        results.append({
            "ransac_plane": plane_number,
            "ransac_points": len(predicted_points),
            "match_rank": rank,
            **match
        })

    # Remove detected plane before finding next one

    remaining = remaining[~inliers]


# ==================================================
# 6. SAVE COMPARISON CSV
# ==================================================

output_path = (
    SCENE / "inspection" /
    "ransac_ground_truth_comparison.csv"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

if results:

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)


# ==================================================
# 7. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 65)

print("GROUND TRUTH COMPARISON COMPLETED")

print("=" * 65)

print("RANSAC planes compared:", len(set(
    r["ransac_plane"] for r in results
)))

print("Ground Truth wall planes:", len(gt_walls))

if results:
    print("\nCSV saved:", output_path.resolve())

print("\nIMPORTANT:")
print("Top 3 matches are geometric candidates,")
print("not yet confirmed semantic wall classifications.")
