import cv2
import numpy as np

image_path = "../input_images/bottle_front.jpg"

# Calibration value obtained from the ruler
pixels_per_cm = 18.6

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

# Find contours
contours, _ = cv2.findContours(
    final_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

if not contours:
    print("ERROR: Bottle could not be detected.")
    exit()

# Select largest object
largest_contour = max(
    contours,
    key=cv2.contourArea
)

# Bounding rectangle
x, y, w, h = cv2.boundingRect(
    largest_contour
)

# Convert pixels to centimetres
width_cm = w / pixels_per_cm
height_cm = h / pixels_per_cm

print("Bottle detected successfully!")
print()
print("Bottle width:", w, "pixels")
print("Bottle height:", h, "pixels")
print()
print("Calibration:", pixels_per_cm, "pixels/cm")
print()
print("Bottle width:", round(width_cm, 2), "cm")
print("Bottle height:", round(height_cm, 2), "cm")

# Draw measurement rectangle
result = image.copy()

cv2.rectangle(
    result,
    (x, y),
    (x + w, y + h),
    (0, 255, 0),
    3
)

# Display measurements
cv2.putText(
    result,
    f"Width: {width_cm:.2f} cm",
    (x, max(y - 30, 30)),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 255, 0),
    2
)

cv2.putText(
    result,
    f"Height: {height_cm:.2f} cm",
    (x, y + h + 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 255, 0),
    2
)

cv2.imshow(
    "Bottle Real-World Measurement",
    result
)

cv2.waitKey(0)
cv2.destroyAllWindows()