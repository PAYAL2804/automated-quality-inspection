import cv2
import numpy as np
import json

image_path = "../input_images/bottle_front.jpg"

# -----------------------------
# LOAD REFERENCE PROFILE
# -----------------------------

with open("../results/reference_profile.json", "r") as file:
    reference = json.load(file)

reference_width = reference["width_cm"]
reference_height = reference["height_cm"]
reference_circularity = reference["circularity"]

pixels_per_cm = reference["pixels_per_cm"]

# Prototype tolerance
tolerance = 0.05

# -----------------------------
# LOAD IMAGE
# -----------------------------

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

# -----------------------------
# BOTTLE SEGMENTATION
# -----------------------------

mask = np.zeros((height, width), np.uint8)

rect = (
    int(width * 0.25),
    int(height * 0.03),
    int(width * 0.50),
    int(height * 0.88)
)

background_model = np.zeros((1, 65), np.float64)
foreground_model = np.zeros((1, 65), np.float64)

cv2.grabCut(
    image,
    mask,
    rect,
    background_model,
    foreground_model,
    7,
    cv2.GC_INIT_WITH_RECT
)

final_mask = np.where(
    (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
    255,
    0
).astype("uint8")

# Clean mask
kernel = np.ones((5, 5), np.uint8)

final_mask = cv2.morphologyEx(
    final_mask,
    cv2.MORPH_OPEN,
    kernel
)

final_mask = cv2.morphologyEx(
    final_mask,
    cv2.MORPH_CLOSE,
    kernel
)

# -----------------------------
# FIND BOTTLE
# -----------------------------

contours, _ = cv2.findContours(
    final_mask,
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

# -----------------------------
# MEASURE BOTTLE
# -----------------------------

x, y, w, h = cv2.boundingRect(
    largest_contour
)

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

width_cm = w / pixels_per_cm
height_cm = h / pixels_per_cm

# -----------------------------
# ACCEPTABLE RANGES
# -----------------------------

width_min = reference_width * (1 - tolerance)
width_max = reference_width * (1 + tolerance)

height_min = reference_height * (1 - tolerance)
height_max = reference_height * (1 + tolerance)

circularity_min = reference_circularity * (1 - tolerance)
circularity_max = reference_circularity * (1 + tolerance)

# -----------------------------
# CHECK CONDITIONS
# -----------------------------

width_ok = width_min <= width_cm <= width_max
height_ok = height_min <= height_cm <= height_max
shape_ok = circularity_min <= circularity <= circularity_max

# Overall decision
if width_ok and height_ok and shape_ok:
    decision = "ACCEPT"
else:
    decision = "REJECT"

# -----------------------------
# PRINT RESULTS
# -----------------------------

print("================================")
print("PRODUCT INSPECTION RESULT")
print("================================")

print()
print("Reference width:", reference_width, "cm")
print("Measured width:", round(width_cm, 2), "cm")
print("Width status:", "PASS" if width_ok else "FAIL")

print()
print("Reference height:", reference_height, "cm")
print("Measured height:", round(height_cm, 2), "cm")
print("Height status:", "PASS" if height_ok else "FAIL")

print()
print("Reference circularity:", round(reference_circularity, 4))
print("Measured circularity:", round(circularity, 4))
print("Shape status:", "PASS" if shape_ok else "FAIL")

print()
print("================================")
print("FINAL DECISION:", decision)
print("================================")

# -----------------------------
# DISPLAY RESULT
# -----------------------------

result = image.copy()

cv2.rectangle(
    result,
    (x, y),
    (x + w, y + h),
    (0, 255, 0),
    3
)

cv2.putText(
    result,
    "Decision: " + decision,
    (30, 50),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    3
)

cv2.imshow(
    "Product Inspection",
    result
)

cv2.waitKey(0)
cv2.destroyAllWindows()