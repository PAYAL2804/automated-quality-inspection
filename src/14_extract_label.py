import cv2
import json

image_path = "../input_images/bottle_front.jpg"

# Load label coordinates
with open("../results/label_profile.json", "r") as file:
    label = json.load(file)

left_x = label["left_x"]
right_x = label["right_x"]
top_y = label["top_y"]
bottom_y = label["bottom_y"]

# Load image
image = cv2.imread(image_path)

if image is None:
    print("ERROR: Bottle image could not be loaded.")
    exit()

# Extract label region
label_image = image[
    top_y:bottom_y,
    left_x:right_x
]

if label_image.size == 0:
    print("ERROR: Label region could not be extracted.")
    exit()

# Save extracted label
output_path = "../output/reference_label.jpg"

cv2.imwrite(
    output_path,
    label_image
)

print("Label extracted successfully!")
print()
print("Label width:", label_image.shape[1], "pixels")
print("Label height:", label_image.shape[0], "pixels")
print()
print("Saved to:")
print(output_path)

# Display label
cv2.imshow(
    "Extracted Bottle Label",
    label_image
)

cv2.waitKey(0)
cv2.destroyAllWindows()