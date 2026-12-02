import cv2
import numpy as np

# ============================================================
# 1. LOAD ARTIFICIAL DEFECTIVE IMAGE
# ============================================================

image_path = "../input_images/bottle_defect_test.jpg"

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Image not found.")
    exit()

image = cv2.resize(
    image,
    (900, 765)
)

# ============================================================
# 2. CONVERT TO GRAYSCALE
# ============================================================

gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

# ============================================================
# 3. FOCUS ONLY ON INTENDED DEFECT AREA
# ============================================================

# We know the artificial mark was created here.
x1 = 450
y1 = 410
x2 = 515
y2 = 470

roi = gray[
    y1:y2,
    x1:x2
]

# ============================================================
# 4. FIND DARK REGIONS
# ============================================================

_, dark_mask = cv2.threshold(
    roi,
    80,
    255,
    cv2.THRESH_BINARY_INV
)

# Remove tiny noise
kernel = np.ones(
    (3, 3),
    np.uint8
)

dark_mask = cv2.morphologyEx(
    dark_mask,
    cv2.MORPH_OPEN,
    kernel
)

dark_mask = cv2.morphologyEx(
    dark_mask,
    cv2.MORPH_CLOSE,
    kernel
)

# ============================================================
# 5. FIND DARK REGIONS
# ============================================================

contours, _ = cv2.findContours(
    dark_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

print()
print("==============================================")
print("ACTUAL ARTIFICIAL DEFECT TEST")
print("==============================================")
print()

defect_found = False

result = image.copy()

for contour in contours:

    area = cv2.contourArea(
        contour
    )

    if area < 10:
        continue

    dx, dy, dw, dh = cv2.boundingRect(
        contour
    )

    # Convert ROI coordinates to full-image coordinates
    dx = dx + x1
    dy = dy + y1

    print(
        "Detected region:",
        "area =", round(area, 2),
        "bbox =", (dx, dy, dw, dh)
    )

    defect_found = True

    cv2.rectangle(
        result,
        (dx, dy),
        (dx + dw, dy + dh),
        (0, 0, 255),
        3
    )

# ============================================================
# 6. RESULT
# ============================================================

print()

if defect_found:
    print("ARTIFICIAL DEFECT: DETECTED")
else:
    print("ARTIFICIAL DEFECT: NOT DETECTED")

print()

cv2.rectangle(
    result,
    (x1, y1),
    (x2, y2),
    (0, 255, 0),
    2
)

cv2.imshow(
    "Actual Defect Detection",
    result
)

cv2.waitKey(0)
cv2.destroyAllWindows()