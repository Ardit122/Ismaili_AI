
from pathlib import Path
import numpy as np
from PIL import Image

SCENE = Path(
    "algorithm_tests/data/structured3d/"
    "downloads/scene_00000/scene_00000"
)

print("ISMAILI AI - STRUCTURED3D INSPECTION")
print("=" * 45)

# Kontrollo fotografite
image_dir = SCENE / "images"

images = sorted([
    p for p in image_dir.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

print("\nPHOTOGRAPHS")
print("Number of images:", len(images))

for image_path in images:
    with Image.open(image_path) as img:
        print(image_path.name, "|", img.size)

# Kontrollo skedaret NPY
print("\nNUMPY FILES")

files = [
    "depth.npy",
    "intrinsics.npy",
    "extrinsics.npy",
    "valid_mask.npy"
]

for filename in files:

    path = SCENE / filename

    print("\n" + filename)

    if not path.exists():
        print("ERROR: File not found!")
        continue

    data = np.load(path, mmap_mode="r")

    print("Shape:", data.shape)
    print("Data type:", data.dtype)

    if np.issubdtype(data.dtype, np.number):

        finite = np.isfinite(data)

        print(
            "Finite values:",
            f"{finite.mean() * 100:.2f}%"
        )

        if finite.any():
            print("Minimum:", float(data[finite].min()))
            print("Maximum:", float(data[finite].max()))

print("\nINSPECTION COMPLETED")
