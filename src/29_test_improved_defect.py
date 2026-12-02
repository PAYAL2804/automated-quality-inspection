import cv2
import numpy as np

# ==============================================
# IMPROVED DEFECT DETECTION TEST
# ==============================================

image_path = "../input_images/bottle_defect_test.jpg"

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Image not found")
    exit()

# Resize
image = cv2.resize(image, (900, 765))

print()
print("==============================================")
print("     IMPROVED DEFECT DETECTION TEST")
print("==============================================")

# ----------------------------------------------
# 1. Convert to grayscale
# ----------------------------------------------

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# ----------------------------------------------
# 2. Detect dark abnormal regions
# ----------------------------------------------

# Threshold for dark regions
dark_mask = cv2.inRange(
    gray,
    0,
    80
)

# ----------------------------------------------
# 3. Remove small noise
# ----------------------------------------------

kernel = np.ones((3, 3), np.uint8)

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

# ----------------------------------------------
# 4. Find dark regions
# ----------------------------------------------

contours, _ = cv2.findContours(
    dark_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

result = image.copy()

defect_count = 0

for contour in contours:

    area = cv2.contourArea(contour)

    # Ignore tiny noise
    if area < 100:
        continue

    # Ignore very large dark regions
    if area > 2000:
        continue

    x, y, w, h = cv2.boundingRect(contour)

    # Ignore regions touching image boundary
    if (
        x <= 5 or
        y <= 5 or
        x + w >= 895 or
        y + h >= 760
    ):
        continue

    defect_count += 1

    cv2.rectangle(
        result,
        (x, y),
        (x + w, y + h),
        (0, 0, 255),
        2
    )

    print(
        "Detected defect:",
        "area =", area,
        "bbox =", (x, y, w, h)
    )

# ----------------------------------------------
# 5. Final status
# ----------------------------------------------

print()
print("----------------------------------------------")
print("Total abnormal regions:", defect_count)
print("----------------------------------------------")

if defect_count == 0:
    print("Defect status: PASS")
else:
    print("Defect status: FAIL")

print("----------------------------------------------")

cv2.imshow(
    "Improved Defect Detection",
    result
)

cv2.waitKey(0)
cv2.destroyAllWindows()