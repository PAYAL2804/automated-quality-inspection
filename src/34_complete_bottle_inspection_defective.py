import cv2
import json
import numpy as np

# ============================================================
# 1. FILE PATHS AND CALIBRATION
# ============================================================

image_path = "../input_images/bottle_defect_test.jpg"

pixels_per_cm = 18.6

# ============================================================
# 2. LOAD IMAGE
# ============================================================

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Bottle image could not be loaded.")
    exit()

# Resize image
display_width = 900

scale = display_width / image.shape[1]

display_height = int(image.shape[0] * scale)

image = cv2.resize(
    image,
    (display_width, display_height)
)

height, width = image.shape[:2]

# ============================================================
# 3. BOTTLE DETECTION USING GRABCUT
# ============================================================

mask = np.zeros(
    (height, width),
    np.uint8
)

rect = (
    int(width * 0.25),
    int(height * 0.03),
    int(width * 0.50),
    int(height * 0.88)
)

background_model = np.zeros(
    (1, 65),
    np.float64
)

foreground_model = np.zeros(
    (1, 65),
    np.float64
)

cv2.grabCut(
    image,
    mask,
    rect,
    background_model,
    foreground_model,
    7,
    cv2.GC_INIT_WITH_RECT
)

bottle_mask = np.where(
    (mask == cv2.GC_FGD) |
    (mask == cv2.GC_PR_FGD),
    255,
    0
).astype("uint8")

# Clean mask
kernel = np.ones(
    (5, 5),
    np.uint8
)

bottle_mask = cv2.morphologyEx(
    bottle_mask,
    cv2.MORPH_OPEN,
    kernel
)

bottle_mask = cv2.morphologyEx(
    bottle_mask,
    cv2.MORPH_CLOSE,
    kernel
)

# ============================================================
# 4. FIND BOTTLE CONTOUR
# ============================================================

contours, _ = cv2.findContours(
    bottle_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

if not contours:
    print("ERROR: Bottle could not be detected.")
    exit()

largest_contour = max(
    contours,
    key=cv2.contourArea
)

# ============================================================
# 5. SIZE MEASUREMENT
# ============================================================

x, y, w, h = cv2.boundingRect(
    largest_contour
)

width_cm = w / pixels_per_cm
height_cm = h / pixels_per_cm

# ============================================================
# 6. SHAPE ANALYSIS
# ============================================================

area = cv2.contourArea(
    largest_contour
)

perimeter = cv2.arcLength(
    largest_contour,
    True
)

circularity = (
    4 * np.pi * area
) / (
    perimeter * perimeter
)

# ============================================================
# 7. LOAD REFERENCE PRODUCT PROFILE
# ============================================================

with open(
    "../results/reference_profile.json",
    "r"
) as file:

    reference = json.load(file)

reference_width = reference["width_cm"]
reference_height = reference["height_cm"]
reference_circularity = reference["circularity"]

# ============================================================
# 8. SIZE AND SHAPE TOLERANCES
# ============================================================

size_tolerance = 0.05

circularity_tolerance = 0.05

# Width check
width_pass = (
    abs(width_cm - reference_width)
    / reference_width
    <= size_tolerance
)

# Height check
height_pass = (
    abs(height_cm - reference_height)
    / reference_height
    <= size_tolerance
)

# Shape check
shape_pass = (
    abs(circularity - reference_circularity)
    / reference_circularity
    <= circularity_tolerance
)

# ============================================================
# 9. LABEL INSPECTION
# ============================================================

with open(
    "../results/reference_label_profile.json",
    "r"
) as file:

    label_reference = json.load(file)

# Label coordinates in original image
left_x = 782
right_x = 1227
top_y = 678
bottom_y = 1220

# IMPORTANT:
# Coordinates were selected on the original 2000 x 1700 image.
# The current image is resized to 900 x 765.
# Therefore convert them to display coordinates.

scale_x = 900 / 2000
scale_y = 765 / 1700

left_x_display = int(left_x * scale_x)
right_x_display = int(right_x * scale_x)
top_y_display = int(top_y * scale_y)
bottom_y_display = int(bottom_y * scale_y)

test_label = image[
    top_y_display:bottom_y_display,
    left_x_display:right_x_display
]

if test_label.size == 0:
    print("ERROR: Label could not be extracted.")
    exit()

# Resize label to reference size
test_label = cv2.resize(
    test_label,
    (
        label_reference["label_width_pixels"],
        label_reference["label_height_pixels"]
    )
)

# Convert to grayscale
gray_label = cv2.cvtColor(
    test_label,
    cv2.COLOR_BGR2GRAY
)

# Brightness
test_brightness = np.mean(
    gray_label
)

# Brightness variation
test_brightness_std = np.std(
    gray_label
)

# Edge density
edges = cv2.Canny(
    gray_label,
    100,
    200
)

edge_pixels = np.sum(
    edges > 0
)

total_pixels = (
    edges.shape[0] *
    edges.shape[1]
)

test_edge_density = (
    edge_pixels /
    total_pixels
)

# Label tolerances
brightness_tolerance = 20
brightness_std_tolerance = 15
edge_tolerance = 0.03

# Label checks
brightness_pass = (
    abs(
        test_brightness -
        label_reference["mean_brightness"]
    )
    <= brightness_tolerance
)

brightness_std_pass = (
    abs(
        test_brightness_std -
        label_reference["brightness_std"]
    )
    <= brightness_std_tolerance
)

edge_pass = (
    abs(
        test_edge_density -
        label_reference["edge_density"]
    )
    <= edge_tolerance
)

label_pass = (
    brightness_pass and
    brightness_std_pass and
    edge_pass
)

# ============================================================
# 10. DEFECT DETECTION USING REFERENCE IMAGE
# ============================================================

# Reference image = known-good bottle
reference_image_path = "../input_images/bottle_front.jpg"

reference_image = cv2.imread(
    reference_image_path
)

if reference_image is None:
    print("ERROR: Reference bottle image could not be loaded.")
    exit()

# Resize reference image to exactly the same size
reference_image = cv2.resize(
    reference_image,
    (display_width, display_height)
)

# Convert both images to grayscale
reference_gray = cv2.cvtColor(
    reference_image,
    cv2.COLOR_BGR2GRAY
)

test_gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

# Calculate pixel-by-pixel difference
difference = cv2.absdiff(
    reference_gray,
    test_gray
)

# Threshold significant differences
_, defect_mask = cv2.threshold(
    difference,
    25,
    255,
    cv2.THRESH_BINARY
)

# Remove small noise
defect_mask = cv2.morphologyEx(
    defect_mask,
    cv2.MORPH_OPEN,
    kernel
)

defect_mask = cv2.morphologyEx(
    defect_mask,
    cv2.MORPH_CLOSE,
    kernel
)

# Find abnormal regions
defect_contours, _ = cv2.findContours(
    defect_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

defect_count = 0

result = image.copy()

for contour in defect_contours:

    defect_area = cv2.contourArea(
        contour
    )

    # Ignore tiny differences
    if defect_area < 50:
        continue

    # Ignore extremely large differences
    if defect_area > 2000:
        continue

    dx, dy, dw, dh = cv2.boundingRect(
        contour
    )

    # Ignore image boundary
    if (
        dx <= 5 or
        dy <= 5 or
        dx + dw >= width - 5 or
        dy + dh >= height - 5
    ):
        continue

    defect_count += 1

    cv2.rectangle(
        result,
        (dx, dy),
        (dx + dw, dy + dh),
        (0, 0, 255),
        2
    )

# Defect status
if defect_count == 0:

    defect_pass = True

else:

    defect_pass = False
# ============================================================
# 11. FINAL DECISION
# ============================================================

final_accept = (
    width_pass and
    height_pass and
    shape_pass and
    label_pass and
    defect_pass
)

if final_accept:

    final_decision = "ACCEPT"

else:

    final_decision = "REJECT"

# ============================================================
# 12. FINAL REPORT
# ============================================================

print()
print("==============================================")
print("        COMPLETE PRODUCT INSPECTION")
print("==============================================")
print()

print("PRODUCT: Bottle")
print()

print("----------------------------------------------")
print("SIZE INSPECTION")
print("----------------------------------------------")

print(
    "Width:",
    round(width_cm, 2),
    "cm",
    "->",
    "PASS" if width_pass else "FAIL"
)

print(
    "Height:",
    round(height_cm, 2),
    "cm",
    "->",
    "PASS" if height_pass else "FAIL"
)

print()

print("----------------------------------------------")
print("SHAPE INSPECTION")
print("----------------------------------------------")

print(
    "Circularity:",
    round(circularity, 4),
    "->",
    "PASS" if shape_pass else "FAIL"
)

print()

print("----------------------------------------------")
print("LABEL INSPECTION")
print("----------------------------------------------")

print(
    "Brightness:",
    round(float(test_brightness), 2),
    "->",
    "PASS" if brightness_pass else "FAIL"
)

print(
    "Brightness variation:",
    round(float(test_brightness_std), 2),
    "->",
    "PASS" if brightness_std_pass else "FAIL"
)

print(
    "Edge density:",
    round(float(test_edge_density), 4),
    "->",
    "PASS" if edge_pass else "FAIL"
)

print(
    "Overall label:",
    "PASS" if label_pass else "FAIL"
)

print()

print("----------------------------------------------")
print("DEFECT INSPECTION")
print("----------------------------------------------")

print(
    "Abnormal regions:",
    defect_count
)

print(
    "Defect status:",
    "PASS" if defect_pass else "FAIL"
)

print()

print("==============================================")
print("FINAL DECISION:", final_decision)
print("==============================================")


# ============================================================
# 12A. SAVE INSPECTION RESULT TO SQLITE DATABASE
# ============================================================

import sqlite3
from pathlib import Path

project_dir = Path(__file__).resolve().parent.parent
database_path = project_dir / "results" / "inspection_history.db"

with sqlite3.connect(database_path) as connection:
    connection.execute("""
        INSERT INTO inspections (
            product_name,
            width_cm,
            height_cm,
            circularity,
            label_brightness,
            label_variation,
            edge_density,
            abnormal_regions,
            size_status,
            shape_status,
            label_status,
            defect_status,
            final_decision
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        "Bottle",
        float(width_cm),
        float(height_cm),
        float(circularity),
        float(test_brightness),
        float(test_brightness_std),
        float(test_edge_density),
        int(defect_count),
        "PASS" if (width_pass and height_pass) else "FAIL",
        "PASS" if shape_pass else "FAIL",
        "PASS" if label_pass else "FAIL",
        "PASS" if defect_pass else "FAIL",
        final_decision
    ))

print("Database: inspection result saved successfully.")

# ============================================================
# 13. DISPLAY RESULT
# ============================================================

cv2.rectangle(
    result,
    (x, y),
    (x + w, y + h),
    (0, 255, 0),
    3
)

cv2.imshow(
    "Complete Bottle Inspection",
    result
)

cv2.waitKey(0)
cv2.destroyAllWindows()