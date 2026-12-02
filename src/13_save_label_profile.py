import json

# Coordinates selected on the 900-pixel display
display_coordinates = {
    "left_x": 352,
    "right_x": 552,
    "top_y": 305,
    "bottom_y": 549
}

# Original image dimensions
original_width = 2000
original_height = 1700

# Display dimensions
display_width = 900
display_height = 765

# Calculate scale
scale_x = original_width / display_width
scale_y = original_height / display_height

# Convert display coordinates to original-image coordinates
label_profile = {
    "product": "Bottle",
    "left_x": round(display_coordinates["left_x"] * scale_x),
    "right_x": round(display_coordinates["right_x"] * scale_x),
    "top_y": round(display_coordinates["top_y"] * scale_y),
    "bottom_y": round(display_coordinates["bottom_y"] * scale_y)
}

# Save corrected profile
with open("../results/label_profile.json", "w") as file:
    json.dump(label_profile, file, indent=4)

print("Corrected label profile created successfully!")
print()
print("Product:", label_profile["product"])
print("Left X:", label_profile["left_x"])
print("Right X:", label_profile["right_x"])
print("Top Y:", label_profile["top_y"])
print("Bottom Y:", label_profile["bottom_y"])
print()
print("Profile saved to:")
print("../results/label_profile.json")