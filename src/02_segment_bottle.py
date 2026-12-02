import cv2

image_path = "../input_images/bottle_front.jpg"

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Image could not be loaded.")
    exit()

# Resize image for display
display_width = 900
scale = display_width / image.shape[1]
display_height = int(image.shape[0] * scale)

display_image = cv2.resize(
    image,
    (display_width, display_height)
)

cv2.imshow("Bottle Image", display_image)

print("Image loaded successfully!")
print("Original width:", image.shape[1], "pixels")
print("Original height:", image.shape[0], "pixels")
print("Display size:", display_width, "x", display_height)

cv2.waitKey(0)
cv2.destroyAllWindows()