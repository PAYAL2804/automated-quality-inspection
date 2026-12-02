import cv2
import numpy as np
import json

# ============================================================
# 1. LOAD IMAGE
# ============================================================

image_path = "../input_images/bottle_defect_test.jpg"

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Image not found.")
    exit()

display_width = 900
display_height = 765

image = cv2.resize(
    image,
    (display_width, display_height)
)

height, width = image.shape[:2]

# ============================================================
# 2. BOTTLE SEGMENTATION
# ============================================================

mask = np.zeros(
    image.shape[:2],
    np.uint8
)

rect = (
    int(width * 0.25),
    int(height * 0.03),
    int(width * 0.50),
    int(height * 0.88)
)

bgdModel = np.zeros(
    (1, 65),
    np.float64
)

fgdModel = np.zeros(
    (1, 65),
    np.float64
)

cv2.grabCut(
    image,
    mask,
    rect,
    bgdModel,
    fgdModel,
    7,
    cv2.GC_INIT_WITH_RECT
)

bottle_mask = np.where(
    (mask == 2) | (mask == 0),
    0,
    255
).astype("uint8")

# ============================================================
# 3. CLEAN MASK
# ============================================================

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
# 4. FIND LARGEST BOTTLE CONTOUR
# ============================================================

contours, _ = cv2.findContours(
    bottle_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

if not contours:
    print("ERROR: Bottle contour not found.")
    exit()

largest_contour = max(
    contours,
    key=cv2.contourArea
)

x, y, w, h = cv2.boundingRect(
    largest_contour
)

# ============================================================
# 5. DEFECT DETECTION
# ============================================================

bottle = cv2.bitwise_and(
    image,
    image,
    mask=bottle_mask
)

gray = cv2.cvtColor(
    bottle,
    cv2.COLOR_BGR2GRAY
)

blurred = cv2.GaussianBlur(
    gray,
    (9, 9),
    0
)

difference = cv2.absdiff(
    gray,
    blurred
)

_, defect_mask = cv2.threshold(
    difference,
    25,
    255,
    cv2.THRESH_BINARY
)

# Keep only bottle area
defect_mask = cv2.bitwise_and(
    defect_mask,
    bottle_mask
)

# Remove noise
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

# ============================================================
# 6. FIND DEFECT REGIONS
# ============================================================

defect_contours, _ = cv2.findContours(
    defect_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

defect_count = 0

result = image.copy()

print()
print("==============================================")
print("DEBUGGING GENUINE BOTTLE DEFECT REGIONS")
print("==============================================")
print()

for contour in defect_contours:

    defect_area = cv2.contourArea(
        contour
    )

    # Ignore very tiny regions
    if defect_area < 20:
        continue

    # Ignore extremely large regions
    if defect_area > 2000:
        continue

    dx, dy, dw, dh = cv2.boundingRect(
        contour
    )

    # Ignore outer bottle boundary
    if (
        dx <= x + 5 or
        dy <= y + 5 or
        dx + dw >= x + w - 5 or
        dy + dh >= y + h - 5
    ):
        continue

    defect_count += 1

    print(
        "DEBUG defect:",
        "area =",
        round(defect_area, 2),
        "bbox =",
        (dx, dy, dw, dh)
    )

    cv2.rectangle(
        result,
        (dx, dy),
        (dx + dw, dy + dh),
        (0, 0, 255),
        2
    )

# ============================================================
# 7. RESULT
# ============================================================

print()
print("----------------------------------------------")
print("Total abnormal regions:", defect_count)
print("----------------------------------------------")
print()

cv2.imshow(
    "Genuine Bottle - Debug Defects",
    result
)

cv2.waitKey(0)
cv2.destroyAllWindows()