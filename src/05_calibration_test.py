import cv2

image_path = "../input_images/bottle_calibration.jpg"

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Calibration image could not be loaded.")
    exit()

print("Calibration image loaded successfully!")
print("Image width:", image.shape[1], "pixels")
print("Image height:", image.shape[0], "pixels")

# Resize for display
display_width = 500
scale = display_width / image.shape[1]
display_height = int(image.shape[0] * scale)

display_image = cv2.resize(
    image,
    (display_width, display_height)
)

cv2.imshow("Bottle + Ruler Calibration Image", display_image)

cv2.waitKey(0)
cv2.destroyAllWindows()