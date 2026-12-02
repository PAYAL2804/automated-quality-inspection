import cv2
import numpy as np

image_path = "../input_images/bottle_front.jpg"

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Image could not be loaded.")
    exit()

# Resize image
display_width = 900
scale = display_width / image.shape[1]
display_height = int(image.shape[0] * scale)

image = cv2.resize(image, (display_width, display_height))

height, width = image.shape[:2]

# GrabCut mask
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

# Foreground mask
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

# Find contours
contours, _ = cv2.findContours(
    final_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

if not contours:
    print("ERROR: Bottle could not be detected.")
    exit()

# Largest object
largest_contour = max(contours, key=cv2.contourArea)

# Bounding rectangle
x, y, w, h = cv2.boundingRect(largest_contour)

print("Bottle detected successfully!")
print("X position:", x, "pixels")
print("Y position:", y, "pixels")
print("Bottle width:", w, "pixels")
print("Bottle height:", h, "pixels")

# Draw measurement rectangle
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
    f"Width: {w}px",
    (x, max(y - 30, 30)),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 255, 0),
    2
)

cv2.putText(
    result,
    f"Height: {h}px",
    (x, y + h + 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 255, 0),
    2
)

cv2.imshow("Bottle Measurements", result)

cv2.waitKey(0)
cv2.destroyAllWindows()