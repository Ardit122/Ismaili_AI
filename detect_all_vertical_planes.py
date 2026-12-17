
from pathlib import Path
import csv
import cv2
import numpy as np
from PIL import Image, ImageDraw

# ==================================================
# ISMAILI AI
# STRUCTURED3D - MULTIPLE VERTICAL PLANE DETECTION
# RANSAC + SVD + CONNECTED COMPONENTS
# ==================================================

SCENE = Path(
    "algorithm_tests/data/structured3d/"
    "downloads/scene_00000/scene_00000"
)

OUTPUT = SCENE / "inspection"
OUTPUT.mkdir(exist_ok=True)

FRAME = 0
STEP = 4

MAX_PLANES = 8
RANSAC_ITERS = 450

DIST_THRESHOLD = 0.025
MAX_NORMAL_Z = 0.20

MIN_INLIERS = 600
MIN_COMPONENT_POINTS = 25

SEED = 42
rng = np.random.default_rng(SEED)

COLORS = [
    (255, 40, 40),
    (40, 150, 255),
    (40, 220, 80),
    (255, 180, 20),
    (200, 60, 255),
    (20, 220, 220),
    (255, 100, 150),
    (180, 180, 40)
]

# ==================================================
# 1. LOAD DATA
# ==================================================

rgb = np.array(
    Image.open(
        SCENE / "images" / f"frame_{FRAME:06d}.jpg"
    ).convert("RGB")
)

depth = np.load(SCENE / "depth.npy")[FRAME]
valid_mask = np.load(SCENE / "valid_mask.npy")[FRAME]

K = np.load(SCENE / "intrinsics.npy")[FRAME]
w2c = np.load(SCENE / "extrinsics.npy")[FRAME]

H, W = depth.shape

print("=" * 55)
print("ISMAILI AI - MULTIPLE VERTICAL PLANE DETECTION")
print("=" * 55)

# ==================================================
# 2. RECONSTRUCT 3D POINT CLOUD
# ==================================================

sampled_y = np.arange(0, H, STEP)
sampled_x = np.arange(0, W, STEP)

grid_y, grid_x = np.meshgrid(
    sampled_y,
    sampled_x,
    indexing="ij"
)

sample_rows, sample_cols = np.indices(
    grid_y.shape
)

z = depth[::STEP, ::STEP]

valid = (
    valid_mask[::STEP, ::STEP]
    & np.isfinite(z)
    & (z > 0)
)

x = (
    (grid_x - K[0, 2])
    * z / K[0, 0]
)

y = (
    (grid_y - K[1, 2])
    * z / K[1, 1]
)

points_camera = np.stack(
    [x[valid], y[valid], z[valid]],
    axis=1
)

rows = sample_rows[valid]
cols = sample_cols[valid]

# Camera-to-world transformation

c2w = np.linalg.inv(w2c)

points_h = np.column_stack([
    points_camera,
    np.ones(len(points_camera))
])

points_world = (
    points_h @ c2w.T
)[:, :3]

print("\n3D points:", len(points_world))

# ==================================================
# 3. SELECT VERTICAL SURFACE CANDIDATES
# ==================================================

# Structured3D world coordinates use Z as vertical.

candidate_mask = (
    (points_world[:, 2] > 0.10)
    & (points_world[:, 2] < 2.75)
)

points = points_world[candidate_mask]

rows = rows[candidate_mask]
cols = cols[candidate_mask]

print("Vertical candidates:", len(points))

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


def plane_distances(points, plane):

    return np.abs(
        points @ plane[:3] + plane[3]
    )


# ==================================================
# 5. RANSAC - FIND ONE VERTICAL PLANE
# ==================================================

def detect_plane(points):

    if len(points) < 3:
        return None, None

    best_plane = None
    best_inliers = None
    best_count = 0

    for _ in range(RANSAC_ITERS):

        idx = rng.choice(
            len(points),
            3,
            replace=False
        )

        plane = fit_plane_three_points(
            points[idx]
        )

        if plane is None:
            continue

        # Vertical plane condition

        if abs(plane[2]) > MAX_NORMAL_Z:
            continue

        distances = plane_distances(
            points,
            plane
        )

        inliers = (
            distances < DIST_THRESHOLD
        )

        count = int(inliers.sum())

        if count > best_count:

            best_count = count
            best_plane = plane
            best_inliers = inliers

    if best_count < MIN_INLIERS:
        return None, None

    # Refine using SVD

    refined = refine_plane(
        points[best_inliers]
    )

    if abs(refined[2]) > MAX_NORMAL_Z:
        return None, None

    # Recalculate inliers

    distances = plane_distances(
        points,
        refined
    )

    refined_inliers = (
        distances < DIST_THRESHOLD
    )

    if refined_inliers.sum() < MIN_INLIERS:
        return None, None

    return refined, refined_inliers


# ==================================================
# 6. CONNECTED COMPONENTS
# ==================================================

def get_largest_component(
    inlier_rows,
    inlier_cols,
    grid_shape
):

    plane_grid = np.zeros(
        grid_shape,
        dtype=np.uint8
    )

    plane_grid[
        inlier_rows,
        inlier_cols
    ] = 1

    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            plane_grid,
            connectivity=8
        )
    )

    if count <= 1:
        return None

    areas = stats[1:, cv2.CC_STAT_AREA]

    largest_label = (
        1 + np.argmax(areas)
    )

    largest_size = int(
        stats[largest_label, cv2.CC_STAT_AREA]
    )

    if largest_size < MIN_COMPONENT_POINTS:
        return None

    return labels, largest_label, largest_size


# ==================================================
# 7. WALL LOCAL COORDINATES
# ==================================================

def calculate_dimensions(
    wall_points,
    normal
):

    vertical = np.array([
        0.0,
        0.0,
        1.0
    ])

    horizontal = np.cross(
        vertical,
        normal
    )

    horizontal /= np.linalg.norm(horizontal)

    origin = wall_points.mean(axis=0)

    relative = wall_points - origin

    u = relative @ horizontal
    v = relative @ vertical

    # Robust visible extents: 2nd to 98th percentile

    u_min, u_max = np.percentile(
        u, [2, 98]
    )

    v_min, v_max = np.percentile(
        v, [2, 98]
    )

    width = u_max - u_min
    height = v_max - v_min

    return width, height, width * height


# ==================================================
# 8. DETECT MULTIPLE PLANES
# ==================================================

remaining_points = points.copy()

remaining_rows = rows.copy()
remaining_cols = cols.copy()

detected_planes = []

for plane_id in range(1, MAX_PLANES + 1):

    print(f"\nSearching for plane {plane_id}...")

    plane, inliers = detect_plane(
        remaining_points
    )

    if plane is None:

        print("No additional significant plane found.")
        break

    plane_points = remaining_points[inliers]

    plane_rows = remaining_rows[inliers]
    plane_cols = remaining_cols[inliers]

    # Connected components

    component = get_largest_component(
        plane_rows,
        plane_cols,
        z.shape
    )

    if component is None:

        print("No sufficiently large connected component.")
        break

    labels, largest_label, largest_size = component

    component_labels = labels[
        plane_rows,
        plane_cols
    ]

    largest_mask = (
        component_labels == largest_label
    )

    largest_points = plane_points[
        largest_mask
    ]

    largest_rows = plane_rows[
        largest_mask
    ]

    largest_cols = plane_cols[
        largest_mask
    ]

    # Dimensions of largest visible component

    normal = plane[:3]
    normal /= np.linalg.norm(normal)

    width, height, area = calculate_dimensions(
        largest_points,
        normal
    )

    detected_planes.append({
        "id": plane_id,
        "plane": plane.copy(),
        "normal": normal.copy(),
        "points": plane_points.copy(),
        "rows": plane_rows.copy(),
        "cols": plane_cols.copy(),
        "largest_points": largest_points.copy(),
        "largest_rows": largest_rows.copy(),
        "largest_cols": largest_cols.copy(),
        "total_points": len(plane_points),
        "largest_component": largest_size,
        "width": float(width),
        "height": float(height),
        "area": float(area)
    })

    print(
        f"Plane {plane_id}: "
        f"{len(plane_points)} points"
    )

    print(
        f"Largest component: {largest_size}"
    )

    print(
        f"Visible width: {width:.3f} m"
    )

    print(
        f"Visible height: {height:.3f} m"
    )

    print(
        f"Visible area estimate: {area:.3f} m2"
    )

    # Remove this plane before searching for another

    keep = ~inliers

    remaining_points = remaining_points[keep]
    remaining_rows = remaining_rows[keep]
    remaining_cols = remaining_cols[keep]


# ==================================================
# 9. CREATE COLORED VISUALIZATION
# ==================================================

overlay = Image.fromarray(rgb.copy())

draw = ImageDraw.Draw(overlay)

for item in detected_planes:

    plane_id = item["id"]

    color = COLORS[
        (plane_id - 1) % len(COLORS)
    ]

    # Draw all points belonging to this plane

    for row, col in zip(
        item["rows"],
        item["cols"]
    ):

        px = int(sampled_x[col])
        py = int(sampled_y[row])

        draw.rectangle(
            (px - 1, py - 1, px + 1, py + 1),
            fill=color
        )

    # Bounding rectangle of largest component

    px_values = sampled_x[
        item["largest_cols"]
    ]

    py_values = sampled_y[
        item["largest_rows"]
    ]

    x1 = int(px_values.min())
    x2 = int(px_values.max())

    y1 = int(py_values.min())
    y2 = int(py_values.max())

    draw.rectangle(
        (x1, y1, x2, y2),
        outline=color,
        width=3
    )

    draw.text(
        (x1 + 5, y1 + 5),
        (
            f"P{plane_id}: "
            f"{item['width']:.2f} x "
            f"{item['height']:.2f} m"
        ),
        fill=color
    )


# Save overlay

overlay_path = (
    OUTPUT / "all_vertical_planes_overlay.png"
)

overlay.save(overlay_path)


# ==================================================
# 10. SAVE SUMMARY CSV
# ==================================================

csv_path = (
    OUTPUT / "vertical_planes_summary.csv"
)

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    fieldnames = [
        "plane_id",
        "total_points",
        "largest_component",
        "visible_width_m",
        "visible_height_m",
        "visible_area_m2",
        "normal_x",
        "normal_y",
        "normal_z"
    ]

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for item in detected_planes:

        n = item["normal"]

        writer.writerow({
            "plane_id": item["id"],
            "total_points": item["total_points"],
            "largest_component": item["largest_component"],
            "visible_width_m": item["width"],
            "visible_height_m": item["height"],
            "visible_area_m2": item["area"],
            "normal_x": n[0],
            "normal_y": n[1],
            "normal_z": n[2]
        })


# ==================================================
# 11. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 55)

print("ISMAILI AI - FINAL PLANE SUMMARY")

print("=" * 55)

print("Detected vertical planes:", len(detected_planes))

print("\nOverlay saved:")
print(overlay_path.resolve())

print("\nCSV saved:")
print(csv_path.resolve())

print("\nMULTIPLE PLANE DETECTION COMPLETED")
