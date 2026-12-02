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

# Initial mask
mask = np.zeros((height, width), np.uint8)

# Rectangle around the bottle
rect = (
    int(width * 0.25),
    int(height * 0.03),
    int(width * 0.50),
    int(height * 0.88)
)

background_model = np.zeros((1, 65), np.float64)
foreground_model = np.zeros((1, 65), np.float64)

# GrabCut
cv2.grabCut(
    image,
    mask,
    rect,
    background_model,
    foreground_model,
    7,
    cv2.GC_INIT_WITH_RECT
)

# Keep foreground only
final_mask = np.where(
    (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
    255,
    0
).astype("uint8")

# Remove small regions/noise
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

# Keep only the largest detected object
clean_mask = np.zeros_like(final_mask)

if contours:
    largest_contour = max(contours, key=cv2.contourArea)

    cv2.drawContours(
        clean_mask,
        [largest_contour],
        -1,
        255,
        -1
    )

# Extract bottle
result = cv2.bitwise_and(
    image,
    image,
    mask=clean_mask
)

print("Improved segmentation completed!")

cv2.imshow("Original Bottle", image)
cv2.imshow("Bottle Without Background", result)

cv2.waitKey(0)
cv2.destroyAllWindows()