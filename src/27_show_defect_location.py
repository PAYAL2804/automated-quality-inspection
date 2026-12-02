import cv2

# Load artificial defective image
image_path = "../input_images/bottle_defect_test.jpg"

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Image not found.")
    exit()

# Image was created at 900 x 765
image = cv2.resize(
    image,
    (900, 765)
)

# Original artificial defect area
x1 = 460
y1 = 420
x2 = 505
y2 = 460

# Draw green rectangle around the intended defect
cv2.rectangle(
    image,
    (x1, y1),
    (x2, y2),
    (0, 255, 0),
    3
)

cv2.putText(
    image,
    "INTENDED DEFECT",
    (x1, y1 - 10),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 255, 0),
    2
)

print("Showing intended artificial defect location.")

cv2.imshow(
    "Artificial Defect Location",
    image
)

cv2.waitKey(0)
cv2.destroyAllWindows()