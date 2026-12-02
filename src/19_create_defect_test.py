import cv2

# --------------------------------
# LOAD ORIGINAL BOTTLE
# --------------------------------

image_path = "../input_images/bottle_front.jpg"

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Bottle image could not be loaded.")
    exit()

# --------------------------------
# RESIZE SAME AS OUR SYSTEM
# --------------------------------

display_width = 900

scale = display_width / image.shape[1]

display_height = int(image.shape[0] * scale)

image = cv2.resize(
    image,
    (display_width, display_height)
)

# --------------------------------
# CREATE ARTIFICIAL DEFECT
# --------------------------------
#
# A small dark irregular mark is added
# inside the bottle body.
#
# This is ONLY for testing the
# computer-vision defect detector.

points = [
    (470, 430),
    (485, 420),
    (500, 432),
    (495, 450),
    (478, 455),
    (465, 445)
]

cv2.fillPoly(
    image,
    [__import__("numpy").array(points, dtype="int32")],
    (30, 30, 30)
)

# --------------------------------
# SAVE TEST IMAGE
# --------------------------------

output_path = "../input_images/bottle_defect_test.jpg"

cv2.imwrite(
    output_path,
    image
)

print("Defective test image created successfully!")
print()
print("Saved to:")
print(output_path)

# --------------------------------
# DISPLAY
# --------------------------------

cv2.imshow(
    "Bottle Defect Test Image",
    image
)

cv2.waitKey(0)
cv2.destroyAllWindows()