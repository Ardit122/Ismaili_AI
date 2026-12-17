
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

# ==================================================
# ISMAILI AI
# STRUCTURED3D - MAIN WALL DETECTION
# RANSAC + 3D GEOMETRY + VISUALIZATION
# ==================================================

SCENE = Path(
    "algorithm_tests/data/structured3d/"
    "downloads/scene_00000/scene_00000"
)

OUTPUT = SCENE / "inspection"
OUTPUT.mkdir(parents=True, exist_ok=True)

FRAME = 0
STEP = 4

RANSAC_ITERS = 400
DIST_THRESHOLD = 0.03  # 3 cm

SEED = 42
np.random.seed(SEED)

# ==================================================
# 1. LOAD DATA
# ==================================================

rgb = np.array(
    Image.open(
        SCENE / "images" / f"frame_{FRAME:06d}.jpg"
    ).convert("RGB")
)

depth = np.load(SCENE / "depth.npy")[FRAME]
mask = np.load(SCENE / "valid_mask.npy")[FRAME]
K = np.load(SCENE / "intrinsics.npy")[FRAME]
w2c = np.load(SCENE / "extrinsics.npy")[FRAME]

H, W = depth.shape

print("ISMAILI AI - MAIN WALL DETECTION")
print("=" * 45)

print("Frame:", FRAME)
print("Image resolution:", W, "x", H)

# ==================================================
# 2. RECONSTRUCT 3D POINTS
# ==================================================

ys, xs = np.mgrid[0:H:STEP, 0:W:STEP]

z = depth[::STEP, ::STEP]

valid = (
    mask[::STEP, ::STEP]
    & np.isfinite(z)
    & (z > 0)
)

# Camera intrinsic parameters

x = (xs - K[0, 2]) * z / K[0, 0]
y = (ys - K[1, 2]) * z / K[1, 1]

# Camera coordinates

points_camera = np.stack(
    [x[valid], y[valid], z[valid]],
    axis=1
)

# Keep correspondence with original image pixels

pixel_x = xs[valid]
pixel_y = ys[valid]

# Transform camera coordinates to world coordinates

c2w = np.linalg.inv(w2c)

points_h = np.column_stack([
    points_camera,
    np.ones(len(points_camera))
])

points_world = (
    points_h @ c2w.T
)[:, :3]

print("\n3D RECONSTRUCTION")
print("Valid points:", len(points_world))

# ==================================================
# 3. SELECT WALL CANDIDATE POINTS
# ==================================================

pts = points_world.copy()

# Z is the vertical axis in this dataset

wall_candidate_mask = (
    (pts[:, 2] > 0.15)
    &
    (pts[:, 2] < 2.70)
)

pts = pts[wall_candidate_mask]

candidate_pixel_x = pixel_x[wall_candidate_mask]
candidate_pixel_y = pixel_y[wall_candidate_mask]

print(
    "Candidate points for wall detection:",
    len(pts)
)

if len(pts) < 3:
    raise RuntimeError(
        "Not enough points for wall detection."
    )

# ==================================================
# 4. PLANE DETECTION FUNCTIONS
# ==================================================

def fit_plane_from_3pts(p1, p2, p3):

    v1 = p2 - p1
    v2 = p3 - p1

    normal = np.cross(v1, v2)

    norm = np.linalg.norm(normal)

    if norm < 1e-8:
        return None

    normal = normal / norm

    d = -np.dot(normal, p1)

    return np.append(normal, d)


def point_plane_distance(points, plane):

    return np.abs(
        points @ plane[:3] + plane[3]
    )


# ==================================================
# 5. RANSAC - DETECT DOMINANT VERTICAL WALL
# ==================================================

best_plane = None
best_inliers = None
best_count = 0

n_points = len(pts)

for _ in range(RANSAC_ITERS):

    idx = np.random.choice(
        n_points,
        3,
        replace=False
    )

    plane = fit_plane_from_3pts(
        pts[idx[0]],
        pts[idx[1]],
        pts[idx[2]]
    )

    if plane is None:
        continue

    normal = plane[:3]

    # Vertical wall condition

    if abs(normal[2]) > 0.2:
        continue

    distances = point_plane_distance(
        pts,
        plane
    )

    inliers = distances < DIST_THRESHOLD

    count = np.sum(inliers)

    if count > best_count:

        best_count = count
        best_plane = plane
        best_inliers = inliers


if best_plane is None:
    raise RuntimeError(
        "No vertical wall plane detected."
    )


# ==================================================
# 6. EXTRACT DETECTED WALL POINTS
# ==================================================

wall_points = pts[best_inliers]

inlier_pixel_x = (
    candidate_pixel_x[best_inliers]
)

inlier_pixel_y = (
    candidate_pixel_y[best_inliers]
)

print("\nWALL DETECTION")
print("Wall inliers:", len(wall_points))

# ==================================================
# 7. CALCULATE WALL DIMENSIONS
# ==================================================

normal = best_plane[:3]

normal = normal / np.linalg.norm(normal)

vertical = np.array([
    0.0,
    0.0,
    1.0
])

# Horizontal direction inside wall plane

u = np.cross(vertical, normal)

u_norm = np.linalg.norm(u)

if u_norm < 1e-8:
    raise RuntimeError(
        "Could not calculate wall direction."
    )

u = u / u_norm

# Vertical direction

v = vertical

origin = wall_points.mean(axis=0)

rel = wall_points - origin

# Project points into wall coordinate system

u_coords = rel @ u
v_coords = rel @ v

# Dimensions

width = (
    u_coords.max() - u_coords.min()
)

height = (
    v_coords.max() - v_coords.min()
)

area = width * height

# ==================================================
# 8. PRINT RESULTS
# ==================================================

print("\nISMAILI AI - MAIN WALL RESULTS")
print("=" * 45)

print("Wall detected successfully.")

print(f"Wall width:  {width:.3f} m")
print(f"Wall height: {height:.3f} m")
print(f"Wall area:   {area:.3f} m2")

print("\nPlane equation:")

print(
    f"{best_plane[0]:.4f}x + "
    f"{best_plane[1]:.4f}y + "
    f"{best_plane[2]:.4f}z + "
    f"{best_plane[3]:.4f} = 0"
)

print("\nNormal vector:", normal)

# ==================================================
# 9. VISUALIZE DETECTED WALL ON RGB IMAGE
# ==================================================

overlay = Image.fromarray(rgb.copy())

draw = ImageDraw.Draw(overlay)

# Draw detected wall points in red

for px, py in zip(
    inlier_pixel_x,
    inlier_pixel_y
):

    draw.ellipse(
        (
            int(px) - 2,
            int(py) - 2,
            int(px) + 2,
            int(py) + 2
        ),
        fill=(255, 0, 0)
    )


# Draw bounding rectangle in green

draw.rectangle(
    (
        int(inlier_pixel_x.min()),
        int(inlier_pixel_y.min()),
        int(inlier_pixel_x.max()),
        int(inlier_pixel_y.max())
    ),
    outline=(0, 255, 0),
    width=3
)

# Save visualization

overlay_path = (
    OUTPUT / "main_wall_overlay.png"
)

overlay.save(overlay_path)

# ==================================================
# 10. SAVE WALL MASK
# ==================================================

wall_mask = Image.new(
    "L",
    (W, H),
    0
)

mask_draw = ImageDraw.Draw(wall_mask)

for px, py in zip(
    inlier_pixel_x,
    inlier_pixel_y
):

    mask_draw.point(
        (int(px), int(py)),
        fill=255
    )

mask_path = OUTPUT / "main_wall_mask.png"

wall_mask.save(mask_path)

# ==================================================
# 11. FINAL SUMMARY
# ==================================================

print("\nVISUALIZATION")
print("--------------------------------")

print(
    "Wall overlay:",
    overlay_path.resolve()
)

print(
    "Wall mask:",
    mask_path.resolve()
)

print("\n================================")
print("MAIN WALL DETECTION COMPLETED")
print("================================")
