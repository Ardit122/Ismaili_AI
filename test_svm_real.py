
import cv2
import numpy as np
from pathlib import Path

# Paths
ROOT = Path("algorithm_tests/data/svm")
IMAGE_PATH = ROOT / "svm_wall_01.jpg"

OUTPUT_PATH = ROOT / "svm_wall_01_rectified.jpg"

# Known wall dimensions
WALL_LENGTH = 5.20
WALL_HEIGHT = 2.95

# Output resolution: 200 pixels per metre
PIXELS_PER_METRE = 200

OUTPUT_WIDTH = int(WALL_LENGTH * PIXELS_PER_METRE)
OUTPUT_HEIGHT = int(WALL_HEIGHT * PIXELS_PER_METRE)

# Load image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

original_height, original_width = image.shape[:2]

# Resize for easier clicking
scale = min(
    1200 / original_width,
    800 / original_height,
    1.0
)

display_width = int(original_width * scale)
display_height = int(original_height * scale)

display_image = cv2.resize(
    image,
    (display_width, display_height)
)

scale_x = original_width / display_width
scale_y = original_height / display_height

points = []

def mouse_callback(event, x, y, flags, param):

    global points

    if event == cv2.EVENT_LBUTTONDOWN:

        if len(points) < 4:

            original_x = x * scale_x
            original_y = y * scale_y

            points.append([
                original_x,
                original_y
            ])

            print(
                f"Point {len(points)} selected: "
                f"({original_x:.1f}, {original_y:.1f})"
            )

def draw_points():

    preview = display_image.copy()

    for i, point in enumerate(points):

        x = int(point[0] / scale_x)
        y = int(point[1] / scale_y)

        cv2.circle(
            preview,
            (x, y),
            7,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            preview,
            str(i + 1),
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    return preview

print("\nISMAILI AI - REAL SVM TEST")
print("--------------------------------")
print("Select the four wall corners in this order:")
print("1. Top-left")
print("2. Top-right")
print("3. Bottom-right")
print("4. Bottom-left")
print("\nPress R to reset.")
print("Press ENTER when all four points are selected.")
print("Press ESC to cancel.")

window = "SVM - Select Wall Corners"

cv2.namedWindow(window)
cv2.setMouseCallback(window, mouse_callback)

while True:

    cv2.imshow(window, draw_points())

    key = cv2.waitKey(20) & 0xFF

    if key == ord("r"):
        points = []
        print("Points reset.")

    elif key in (13, 10):

        if len(points) == 4:
            break

        print("Please select all four corners first.")

    elif key == 27:
        cv2.destroyAllWindows()
        raise SystemExit("Test cancelled.")

cv2.destroyAllWindows()

# Convert selected points
source_points = np.float32(points)

# Known metric wall coordinates
destination_points = np.float32([
    [0, 0],
    [OUTPUT_WIDTH - 1, 0],
    [OUTPUT_WIDTH - 1, OUTPUT_HEIGHT - 1],
    [0, OUTPUT_HEIGHT - 1]
])

# Calculate perspective transformation
H = cv2.getPerspectiveTransform(
    source_points,
    destination_points
)

# Rectify the wall
rectified = cv2.warpPerspective(
    image,
    H,
    (OUTPUT_WIDTH, OUTPUT_HEIGHT)
)

# Save results
cv2.imwrite(
    str(OUTPUT_PATH),
    rectified
)

np.save(
    ROOT / "svm_homography.npy",
    H
)

np.save(
    ROOT / "svm_wall_corners.npy",
    source_points
)

print("\nSVM RECTIFICATION COMPLETED")
print("--------------------------------")
print(f"Wall length: {WALL_LENGTH:.2f} m")
print(f"Wall height: {WALL_HEIGHT:.2f} m")
print(
    f"Wall area: "
    f"{WALL_LENGTH * WALL_HEIGHT:.2f} m2"
)
print(
    f"Output resolution: "
    f"{OUTPUT_WIDTH} x {OUTPUT_HEIGHT}"
)
print(f"Saved image: {OUTPUT_PATH}")
