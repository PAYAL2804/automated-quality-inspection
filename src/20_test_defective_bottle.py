import cv2
import numpy as np

# --------------------------------
# TEST IMAGE
# --------------------------------

image_path = "../input_images/bottle_defect_test.jpg"

# --------------------------------
# LOAD IMAGE
# --------------------------------

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Defective test image could not be loaded.")
    exit()

# --------------------------------
# RESIZE IMAGE
# --------------------------------

display_width = 900

scale = display_width / image.shape[1]

display_height = int(image.shape[0] * scale)

image = cv2.resize(
    image,
    (display_width, display_height)
)

height, width = image.shape[:2]

# --------------------------------
# BOTTLE SEGMENTATION
# --------------------------------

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

# --------------------------------
# CREATE BOTTLE MASK
# --------------------------------

bottle_mask = np.where(
    (mask == cv2.GC_FGD) |
    (mask == cv2.GC_PR_FGD),
    255,
    0
).astype("uint8")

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

# --------------------------------
# FIND BOTTLE
# --------------------------------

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

clean_mask = np.zeros_like(
    bottle_mask
)

cv2.drawContours(
    clean_mask,
    [largest_contour],
    -1,
    255,
    -1
)

# --------------------------------
# BOTTLE BOUNDING BOX
# --------------------------------

x, y, w, h = cv2.boundingRect(
    largest_contour
)

# --------------------------------
# CONVERT TO GRAYSCALE
# --------------------------------

bottle = cv2.bitwise_and(
    image,
    image,
    mask=clean_mask
)

gray = cv2.cvtColor(
    bottle,
    cv2.COLOR_BGR2GRAY
)

# --------------------------------
# LOCAL DIFFERENCE DETECTION
# --------------------------------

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

# Keep only bottle
defect_mask = cv2.bitwise_and(
    defect_mask,
    clean_mask
)

# --------------------------------
# REMOVE SMALL NOISE
# --------------------------------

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

# --------------------------------
# FIND DEFECTS
# --------------------------------

defect_contours, _ = cv2.findContours(
    defect_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

result = image.copy()

defect_count = 0

for contour in defect_contours:

    area = cv2.contourArea(
        contour
    )

    if area < 20:
        continue

    if area > 2000:
        continue

    dx, dy, dw, dh = cv2.boundingRect(
        contour
    )

    # Ignore bottle boundary
    if (
        dx <= x + 5 or
        dy <= y + 5 or
        dx + dw >= x + w - 5 or
        dy + dh >= y + h - 5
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

# --------------------------------
# FINAL TEST RESULT
# --------------------------------

if defect_count == 0:
    defect_status = "PASS"
else:
    defect_status = "REVIEW"

# --------------------------------
# PRINT
# --------------------------------

print("================================")
print("DEFECTIVE BOTTLE TEST")
print("================================")
print()

print(
    "Possible abnormal regions:",
    defect_count
)

print(
    "Defect status:",
    defect_status
)

print()
print("================================")

# --------------------------------
# DISPLAY
# --------------------------------

cv2.imshow(
    "Defective Bottle Detection",
    result
)

cv2.waitKey(0)
cv2.destroyAllWindows()