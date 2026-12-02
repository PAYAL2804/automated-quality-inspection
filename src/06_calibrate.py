import cv2

image_path = "../input_images/bottle_calibration.jpg"

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Calibration image could not be loaded.")
    exit()

# Resize image for display
display_width = 500
scale = display_width / image.shape[1]
display_height = int(image.shape[0] * scale)

display_image = cv2.resize(
    image,
    (display_width, display_height)
)

points = []


def click_event(event, x, y, flags, param):

    if event == cv2.EVENT_LBUTTONDOWN:

        points.append((x, y))

        cv2.circle(
            display_image,
            (x, y),
            5,
            (0, 255, 0),
            -1
        )

        cv2.imshow("Calibration Image", display_image)


cv2.imshow("Calibration Image", display_image)

cv2.setMouseCallback(
    "Calibration Image",
    click_event
)

print("Calibration image loaded!")
print()
print("CLICK 1: Top of the 30 cm ruler")
print("CLICK 2: Bottom of the 30 cm ruler")
print("Press Q after clicking both points.")

while True:

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

cv2.destroyAllWindows()


if len(points) == 2:

    x1, y1 = points[0]
    x2, y2 = points[1]

    ruler_pixels = abs(y2 - y1)

    pixels_per_cm = ruler_pixels / 30

    print()
    print("Calibration completed!")
    print("Ruler length:", ruler_pixels, "pixels")
    print("Known length: 30 cm")
    print("Pixels per cm:", pixels_per_cm)

else:

    print()
    print("ERROR: Please select exactly two points.")