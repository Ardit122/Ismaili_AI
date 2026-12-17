
from pathlib import Path
import numpy as np
from PIL import Image

SCENE = Path(
    "algorithm_tests/data/structured3d/"
    "downloads/scene_00000/scene_00000"
)

depth = np.load(SCENE / "depth.npy")
mask = np.load(SCENE / "valid_mask.npy")
K = np.load(SCENE / "intrinsics.npy")
poses = np.load(SCENE / "extrinsics.npy")

print("STRUCTURED3D QUALITY CHECK")
print("=" * 45)

for i in range(len(depth)):

    valid = (
        mask[i]
        & np.isfinite(depth[i])
        & (depth[i] > 0)
    )

    values = depth[i][valid]

    print(
        f"\nFrame {i:02d} | "
        f"Valid: {valid.mean()*100:.2f}%"
    )

    print(f"Min depth: {values.min():.3f} m")
    print(f"Median depth: {np.median(values):.3f} m")
    print(f"95th percentile: {np.percentile(values, 95):.3f} m")
    print(f"Max depth: {values.max():.3f} m")

print("\nFIRST CAMERA INTRINSICS:")
print(K[0])

print("\nFIRST CAMERA EXTRINSICS:")
print(poses[0])

# Create visual previews
preview_dir = SCENE / "inspection"
preview_dir.mkdir(exist_ok=True)

d = depth[0]
valid = mask[0] & np.isfinite(d) & (d > 0)

normalized = np.zeros(d.shape, dtype=np.uint8)
normalized[valid] = (
    np.clip((d[valid] - 0.05) / (7.0 - 0.05), 0, 1)
    * 255
).astype(np.uint8)

Image.fromarray(normalized).save(
    preview_dir / "depth_preview.png"
)

Image.fromarray(
    mask[0].astype(np.uint8) * 255
).save(
    preview_dir / "valid_mask_preview.png"
)

print("\nPreviews saved in:", preview_dir)
print("QUALITY CHECK COMPLETED")
