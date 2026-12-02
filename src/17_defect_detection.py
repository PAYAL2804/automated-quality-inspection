import cv2
import numpy as np

# --------------------------------
# FILE PATH
# --------------------------------

image_path = "../input_images/bottle_front.jpg"

# --------------------------------
# LOAD IMAGE
# --------------------------------

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Bottle image could not be loaded.")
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

# --------------------------------
# CLEAN MASK
# --------------------------------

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
# FIND BOTTLE CONTOUR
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

# Create clean bottle mask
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
# EXTRACT BOTTLE
# --------------------------------

bottle = cv2.bitwise_and(
    image,
    image,
    mask=clean_mask
)

# --------------------------------
# CONVERT TO GRAYSCALE
# --------------------------------

gray = cv2.cvtColor(
    bottle,
    cv2.COLOR_BGR2GRAY
)

# --------------------------------
# EDGE DETECTION
# --------------------------------

edges = cv2.Canny(
    gray,
    100,
    200
)

# Keep only edges inside bottle
edges = cv2.bitwise_and(
    edges,
    edges,
    mask=clean_mask
)

# --------------------------------
# FIND POSSIBLE DEFECT REGIONS
# --------------------------------

defect_contours, _ = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

result = image.copy()

defect_count = 0

for contour in defect_contours:

    area = cv2.contourArea(contour)

    # Ignore extremely small regions
    if area < 20:
        continue

    x, y, w, h = cv2.boundingRect(
        contour
    )

    # Ignore very large regions
    if area > 5000:
        continue

    defect_count += 1

    cv2.rectangle(
        result,
        (x, y),
        (x + w, y + h),
        (0, 0, 255),
        2
    )

# --------------------------------
# DEFECT DECISION
# --------------------------------

if defect_count == 0:

    defect_status = "PASS"

else:

    defect_status = "REVIEW"

# --------------------------------
# PRINT RESULTS
# --------------------------------

print("================================")
print("DEFECT DETECTION RESULT")
print("================================")
print()

print(
    "Possible defect regions:",
    defect_count
)

print()

print(
    "Defect status:",
    defect_status
)

print()

print("================================")

# --------------------------------
# DISPLAY RESULT
# --------------------------------

cv2.imshow(
    "Possible Defect Regions",
    result
)

cv2.waitKey(0)
cv2.destroyAllWindows()