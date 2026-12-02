import cv2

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

points = []

print("LABEL COORDINATE SELECTION")
print()
print("Click these 4 points on the label:")
print("1. Top-left corner")
print("2. Top-right corner")
print("3. Bottom-right corner")
print("4. Bottom-left corner")
print()
print("Press Q after selecting all 4 points.")


def click_event(event, x, y, flags, param):

    if event == cv2.EVENT_LBUTTONDOWN:

        if len(points) < 4:

            points.append((x, y))

            cv2.circle(
                image,
                (x, y),
                6,
                (0, 255, 0),
                -1
            )

            cv2.putText(
                image,
                str(len(points)),
                (x + 10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "Select Label Corners",
                image
            )


cv2.imshow(
    "Select Label Corners",
    image
)

cv2.setMouseCallback(
    "Select Label Corners",
    click_event
)

while True:

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

cv2.destroyAllWindows()


if len(points) == 4:

    print()
    print("Label coordinates selected successfully!")
    print()

    print("Top-left:", points[0])
    print("Top-right:", points[1])
    print("Bottom-right:", points[2])
    print("Bottom-left:", points[3])

    left_x = min(point[0] for point in points)
    right_x = max(point[0] for point in points)
    top_y = min(point[1] for point in points)
    bottom_y = max(point[1] for point in points)

    print()
    print("Label region:")
    print("Left X:", left_x)
    print("Right X:", right_x)
    print("Top Y:", top_y)
    print("Bottom Y:", bottom_y)

else:

    print()
    print("ERROR: Please select exactly 4 points.")