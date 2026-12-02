import cv2
import numpy as np

# ==============================================
# REFERENCE DIFFERENCE DEFECT DETECTION
# ==============================================

reference_path = "../input_images/bottle_front.jpg"
test_path = "../input_images/bottle_defect_test.jpg"

reference = cv2.imread(reference_path)
test = cv2.imread(test_path)

if reference is None:
    print("ERROR: Reference image not found")
    exit()

if test is None:
    print("ERROR: Test image not found")
    exit()

# ----------------------------------------------
# 1. Resize both images
# ----------------------------------------------

reference = cv2.resize(reference, (900, 765))
test = cv2.resize(test, (900, 765))

print()
print("==============================================")
print("   REFERENCE DIFFERENCE DEFECT DETECTION")
print("==============================================")

# ----------------------------------------------
# 2. Convert to grayscale
# ----------------------------------------------

reference_gray = cv2.cvtColor(
    reference,
    cv2.COLOR_BGR2GRAY
)

test_gray = cv2.cvtColor(
    test,
    cv2.COLOR_BGR2GRAY
)

# ----------------------------------------------
# 3. Calculate absolute difference
# ----------------------------------------------

difference = cv2.absdiff(
    reference_gray,
    test_gray
)

# ----------------------------------------------
# 4. Threshold differences
# ----------------------------------------------

_, difference_mask = cv2.threshold(
    difference,
    25,
    255,
    cv2.THRESH_BINARY
)

# ----------------------------------------------
# 5. Remove small noise
# ----------------------------------------------

kernel = np.ones((3, 3), np.uint8)

difference_mask = cv2.morphologyEx(
    difference_mask,
    cv2.MORPH_OPEN,
    kernel
)

difference_mask = cv2.morphologyEx(
    difference_mask,
    cv2.MORPH_CLOSE,
    kernel
)

# ----------------------------------------------
# 6. Find abnormal regions
# ----------------------------------------------

contours, _ = cv2.findContours(
    difference_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

result = test.copy()

defect_count = 0

for contour in contours:

    area = cv2.contourArea(contour)

    # Ignore tiny differences
    if area < 50:
        continue

    # Ignore extremely large differences
    if area > 2000:
        continue

    x, y, w, h = cv2.boundingRect(contour)

    # Ignore image boundary
    if (
        x <= 5 or
        y <= 5 or
        x + w >= 895 or
        y + h >= 760
    ):
        continue

    defect_count += 1

    print(
        "Detected abnormal region:",
        "area =", area,
        "bbox =", (x, y, w, h)
    )

    cv2.rectangle(
        result,
        (x, y),
        (x + w, y + h),
        (0, 0, 255),
        2
    )

# ----------------------------------------------
# 7. Final result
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
    "Reference Difference Detection",
    result
)

cv2.waitKey(0)
cv2.destroyAllWindows()