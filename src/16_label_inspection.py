import cv2
import json
import numpy as np

# --------------------------------
# FILE PATHS
# --------------------------------

reference_path = "../output/reference_label.jpg"
test_image_path = "../input_images/bottle_front.jpg"

# --------------------------------
# LOAD REFERENCE LABEL PROFILE
# --------------------------------

with open(
    "../results/reference_label_profile.json",
    "r"
) as file:

    reference = json.load(file)

# --------------------------------
# LOAD TEST IMAGE
# --------------------------------

image = cv2.imread(test_image_path)

if image is None:
    print("ERROR: Test bottle image could not be loaded.")
    exit()

# --------------------------------
# USE SAME LABEL REGION
# --------------------------------

left_x = 782
right_x = 1227
top_y = 678
bottom_y = 1220

test_label = image[
    top_y:bottom_y,
    left_x:right_x
]

if test_label.size == 0:
    print("ERROR: Test label could not be extracted.")
    exit()

# --------------------------------
# RESIZE TEST LABEL
# --------------------------------

test_label = cv2.resize(
    test_label,
    (
        reference["label_width_pixels"],
        reference["label_height_pixels"]
    )
)

# --------------------------------
# CONVERT TO GRAYSCALE
# --------------------------------

gray_test = cv2.cvtColor(
    test_label,
    cv2.COLOR_BGR2GRAY
)

# --------------------------------
# CALCULATE TEST FEATURES
# --------------------------------

mean_brightness = np.mean(gray_test)

std_brightness = np.std(gray_test)

edges = cv2.Canny(
    gray_test,
    100,
    200
)

edge_pixels = np.sum(edges > 0)

total_pixels = edges.shape[0] * edges.shape[1]

edge_density = edge_pixels / total_pixels

# --------------------------------
# COMPARE WITH REFERENCE
# --------------------------------

brightness_difference = abs(
    mean_brightness -
    reference["mean_brightness"]
)

std_difference = abs(
    std_brightness -
    reference["brightness_std"]
)

edge_difference = abs(
    edge_density -
    reference["edge_density"]
)

# --------------------------------
# TOLERANCES
# --------------------------------

brightness_tolerance = 20

std_tolerance = 15

edge_tolerance = 0.03

# --------------------------------
# PASS / FAIL
# --------------------------------

brightness_pass = (
    brightness_difference <= brightness_tolerance
)

std_pass = (
    std_difference <= std_tolerance
)

edge_pass = (
    edge_difference <= edge_tolerance
)

# --------------------------------
# FINAL LABEL DECISION
# --------------------------------

if (
    brightness_pass
    and std_pass
    and edge_pass
):

    label_status = "PASS"

else:

    label_status = "FAIL"

# --------------------------------
# DISPLAY RESULTS
# --------------------------------

print("================================")
print("LABEL INSPECTION RESULT")
print("================================")
print()

print(
    "Reference brightness:",
    reference["mean_brightness"]
)

print(
    "Test brightness:",
    round(float(mean_brightness), 2)
)

print(
    "Brightness difference:",
    round(float(brightness_difference), 2)
)

print(
    "Brightness status:",
    "PASS" if brightness_pass else "FAIL"
)

print()

print(
    "Reference brightness variation:",
    reference["brightness_std"]
)

print(
    "Test brightness variation:",
    round(float(std_brightness), 2)
)

print(
    "Variation difference:",
    round(float(std_difference), 2)
)

print(
    "Variation status:",
    "PASS" if std_pass else "FAIL"
)

print()

print(
    "Reference edge density:",
    reference["edge_density"]
)

print(
    "Test edge density:",
    round(float(edge_density), 4)
)

print(
    "Edge density difference:",
    round(float(edge_difference), 4)
)

print(
    "Edge status:",
    "PASS" if edge_pass else "FAIL"
)

print()
print("================================")
print("LABEL STATUS:", label_status)
print("================================")