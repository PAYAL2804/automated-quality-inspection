import cv2
import json
import numpy as np

# Load the extracted reference label
label_path = "../output/reference_label.jpg"

label = cv2.imread(label_path)

if label is None:
    print("ERROR: Reference label could not be loaded.")
    exit()

# Convert label to grayscale
gray_label = cv2.cvtColor(
    label,
    cv2.COLOR_BGR2GRAY
)

# Calculate basic appearance features
mean_brightness = np.mean(gray_label)
std_brightness = np.std(gray_label)

# Calculate edge information
edges = cv2.Canny(
    gray_label,
    100,
    200
)

edge_pixels = np.sum(edges > 0)
total_pixels = edges.shape[0] * edges.shape[1]

edge_density = edge_pixels / total_pixels

# Create reference profile
label_profile = {
    "label_width_pixels": int(label.shape[1]),
    "label_height_pixels": int(label.shape[0]),
    "mean_brightness": round(float(mean_brightness), 2),
    "brightness_std": round(float(std_brightness), 2),
    "edge_density": round(float(edge_density), 4)
}

# Save profile
with open(
    "../results/reference_label_profile.json",
    "w"
) as file:

    json.dump(
        label_profile,
        file,
        indent=4
    )

print("Reference label profile created successfully!")
print()
print("Label width:", label_profile["label_width_pixels"], "pixels")
print("Label height:", label_profile["label_height_pixels"], "pixels")
print("Mean brightness:", label_profile["mean_brightness"])
print("Brightness variation:", label_profile["brightness_std"])
print("Edge density:", label_profile["edge_density"])
print()
print("Profile saved to:")
print("../results/reference_label_profile.json")