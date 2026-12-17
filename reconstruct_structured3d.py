
from pathlib import Path
import numpy as np
from PIL import Image

SCENE = Path(
    "algorithm_tests/data/structured3d/"
    "downloads/scene_00000/scene_00000"
)

OUTPUT = SCENE / "inspection"
OUTPUT.mkdir(exist_ok=True)

FRAME = 0
STEP = 4

# Load data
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

# Sample pixels for a manageable 3D preview
ys, xs = np.mgrid[0:H:STEP, 0:W:STEP]

z = depth[::STEP, ::STEP]
valid = (
    mask[::STEP, ::STEP]
    & np.isfinite(z)
    & (z > 0)
)

x = (xs - K[0, 2]) * z / K[0, 0]
y = (ys - K[1, 2]) * z / K[1, 1]

# Camera coordinates
points_camera = np.stack(
    [x[valid], y[valid], z[valid]],
    axis=1
)

# Transform camera coordinates to world coordinates
c2w = np.linalg.inv(w2c)

points_h = np.column_stack([
    points_camera,
    np.ones(len(points_camera))
])

points_world = (points_h @ c2w.T)[:, :3]

colors = rgb[::STEP, ::STEP][valid]

# Save colored point cloud
ply_path = OUTPUT / "frame_000000_pointcloud.ply"

with open(ply_path, "w", encoding="utf-8") as f:

    f.write("ply\n")
    f.write("format ascii 1.0\n")
    f.write(f"element vertex {len(points_world)}\n")
    f.write("property float x\n")
    f.write("property float y\n")
    f.write("property float z\n")
    f.write("property uchar red\n")
    f.write("property uchar green\n")
    f.write("property uchar blue\n")
    f.write("end_header\n")

    for point, color in zip(points_world, colors):
        f.write(
            f"{point[0]:.5f} "
            f"{point[1]:.5f} "
            f"{point[2]:.5f} "
            f"{int(color[0])} "
            f"{int(color[1])} "
            f"{int(color[2])}\n"
        )

print("STRUCTURED3D 3D RECONSTRUCTION")
print("--------------------------------")
print("Frame:", FRAME)
print("Valid 3D points:", len(points_world))

print("\nWorld coordinate ranges:")

for axis, name in enumerate(["X", "Y", "Z"]):
    print(
        f"{name}: "
        f"{points_world[:, axis].min():.3f} m "
        f"to {points_world[:, axis].max():.3f} m"
    )

print("\nSaved:", ply_path.resolve())
print("3D reconstruction completed.")
