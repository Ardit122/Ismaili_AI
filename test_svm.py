
import cv2
import numpy as np

# Dimensionet reale të murit sintetik
wall = np.float32([
    [0, 0],
    [5, 0],
    [5, 2.8],
    [0, 2.8]
])

# Objekt referues 1 x 1 metër
reference = np.float32([
    [1, 1],
    [2, 1],
    [2, 2],
    [1, 2]
])

# Simulimi i perspektivës së kamerës
camera = np.array([
    [160, 25, 100],
    [15, 150, 80],
    [0.04, 0.02, 1]
], dtype=np.float64)

wall_pixels = cv2.perspectiveTransform(
    wall.reshape(-1, 1, 2), camera
).reshape(-1, 2)

reference_pixels = cv2.perspectiveTransform(
    reference.reshape(-1, 1, 2), camera
).reshape(-1, 2)

# Kalibrimi duke përdorur objektin referues
H = cv2.getPerspectiveTransform(
    reference_pixels, reference
)

# Rikthimi i pikselëve në dimensione reale
measured = cv2.perspectiveTransform(
    wall_pixels.reshape(-1, 1, 2), H
).reshape(-1, 2)

length = np.linalg.norm(measured[1] - measured[0])
height = np.linalg.norm(measured[3] - measured[0])
area = length * height

print("ISMAILI AI - SINGLE VIEW METROLOGY")
print("--------------------------------")
print(f"Gjatesia: {length:.2f} m")
print(f"Lartesia: {height:.2f} m")
print(f"Siperfaqja: {area:.2f} m2")
print(f"Gabimi: {abs(area - 14):.6f} m2")
