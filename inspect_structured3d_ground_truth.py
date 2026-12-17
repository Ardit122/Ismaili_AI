
from pathlib import Path
from collections import Counter
from zipfile import ZipFile
import json

ROOT = Path("algorithm_tests/data/structured3d")
SCENE_ID = "scene_00000"

print("=" * 60)
print("ISMAILI AI - STRUCTURED3D GROUND TRUTH")
print("=" * 60)


# ==================================================
# 1. FIND OFFICIAL 3D ANNOTATION
# ==================================================

annotation = None
source = None

# Search extracted files first

files = [
    p for p in ROOT.rglob("annotation_3d.json")
    if SCENE_ID in p.parts
]

if files:

    source = files[0]

    with open(source, encoding="utf-8") as f:
        annotation = json.load(f)

# Search ZIP archive if not extracted

if annotation is None:

    archives = list(
        ROOT.rglob("Structured3D_annotation_3d.zip")
    )

    for archive in archives:

        with ZipFile(archive) as z:

            matches = [
                name for name in z.namelist()
                if name.replace("\\", "/").endswith(
                    f"{SCENE_ID}/annotation_3d.json"
                )
            ]

            if matches:

                source = archive

                annotation = json.loads(
                    z.read(matches[0]).decode("utf-8")
                )

                break


if annotation is None:

    print("\nANNOTATION NOT FOUND")

    print("Please check whether the annotation archive")
    print("has been downloaded or extracted.")

    raise SystemExit


print("\nAnnotation source:", source)
print("Available keys:", list(annotation.keys()))


# ==================================================
# 2. STRUCTURAL PLANES
# ==================================================

planes = annotation.get("planes", [])

print("\nSTRUCTURAL PLANES")
print("-" * 50)

print("Total planes:", len(planes))

plane_types = Counter(
    p.get("type", "unknown")
    for p in planes
)

for kind, count in plane_types.items():
    print(f"{kind}: {count}")


for plane in planes:

    print(
        f"\nID: {plane.get('ID')}"
        f"\nType: {plane.get('type')}"
        f"\nNormal: {plane.get('normal')}"
        f"\nOffset: {plane.get('offset')}"
    )


# ==================================================
# 3. SEMANTIC ANNOTATIONS
# ==================================================

semantics = annotation.get("semantics", [])

print("\nSEMANTIC ANNOTATIONS")
print("-" * 50)

print("Total semantic elements:", len(semantics))

semantic_types = Counter(
    s.get("type", "unknown")
    for s in semantics
)

for kind, count in semantic_types.items():
    print(f"{kind}: {count}")


for item in semantics:

    print(
        f"\nID: {item.get('ID')}"
        f"\nType: {item.get('type')}"
        f"\nRelated planes: {item.get('planeID')}"
    )


# ==================================================
# 4. STRUCTURAL GEOMETRY
# ==================================================

junctions = annotation.get("junctions", [])
lines = annotation.get("lines", [])

print("\nGEOMETRY")
print("-" * 50)

print("Junctions:", len(junctions))
print("Lines:", len(lines))

print("Plane-line matrix:",
      len(annotation.get("planeLineMatrix", [])))

print("Line-junction matrix:",
      len(annotation.get("lineJunctionMatrix", [])))


# ==================================================
# 5. FIND PERSPECTIVE LAYOUT ANNOTATIONS
# ==================================================

print("\nPERSPECTIVE LAYOUT FILES")
print("-" * 50)

layouts = [
    p for p in ROOT.rglob("layout.json")
    if SCENE_ID in p.parts
]

print("Layout files found:", len(layouts))

for layout_path in layouts[:15]:

    with open(layout_path, encoding="utf-8") as f:
        layout = json.load(f)

    print("\nFile:", layout_path)
    print("Keys:", list(layout.keys()))

    for plane in layout.get("planes", []):

        print(
            "Plane:",
            plane.get("ID"),
            "| Type:",
            plane.get("type"),
            "| Visible mask polygons:",
            len(plane.get("visible_mask", [])),
            "| Amodal mask polygons:",
            len(plane.get("amodal_mask", []))
        )


# ==================================================
# 6. FINAL REPORT
# ==================================================

print("\n" + "=" * 60)
print("GROUND TRUTH INSPECTION COMPLETED")
print("=" * 60)
