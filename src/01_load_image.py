import cv2

image_path = "../input_images/bottle_front.jpg"

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Image could not be loaded.")
else:
    print("Image loaded successfully!")
    print("Image width:", image.shape[1], "pixels")
    print("Image height:", image.shape[0], "pixels")

    cv2.imshow("Bottle Front View", image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()