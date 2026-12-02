import cv2
import numpy as np

image_path = "../input_images/bottle_front.jpg"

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

# Create foreground mask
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
# FIND BOTTLE CONTOUR
# -----------------------------

contours, _ = cv2.findContours(
    final_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

if not contours:
    print("ERROR: Bottle contour not found.")
    exit()

# Largest contour = bottle
largest_contour = max(
    contours,
    key=cv2.contourArea
)

# -----------------------------
# SHAPE MEASUREMENTS
# -----------------------------

area = cv2.contourArea(largest_contour)

perimeter = cv2.arcLength(
    largest_contour,
    True
)

# Circularity
circularity = (4 * np.pi * area) / (perimeter * perimeter)

# -----------------------------
# DISPLAY RESULTS
# -----------------------------

result = image.copy()

cv2.drawContours(
    result,
    [largest_contour],
    -1,
    (0, 255, 0),
    3
)

print("Shape analysis completed!")
print()
print("Bottle contour detected.")
print("Contour area:", round(area, 2), "pixels")
print("Contour perimeter:", round(perimeter, 2), "pixels")
print("Circularity:", round(circularity, 4))

cv2.imshow(
    "Bottle Shape Analysis",
    result
)

cv2.waitKey(0)
cv2.destroyAllWindows()