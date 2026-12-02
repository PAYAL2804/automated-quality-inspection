import json

# Reference bottle measurements
reference_profile = {
    "product": "Bottle",
    "width_cm": 10.86,
    "height_cm": 32.37,
    "area_pixels": 102926.0,
    "perimeter_pixels": 1567.81,
    "circularity": 0.5262,
    "pixels_per_cm": 18.6
}

# Save the reference profile
with open("../results/reference_profile.json", "w") as file:
    json.dump(reference_profile, file, indent=4)

print("Reference bottle profile created successfully!")
print()
print("Product:", reference_profile["product"])
print("Reference width:", reference_profile["width_cm"], "cm")
print("Reference height:", reference_profile["height_cm"], "cm")
print("Reference circularity:", reference_profile["circularity"])
print()
print("Profile saved to:")
print("../results/reference_profile.json")