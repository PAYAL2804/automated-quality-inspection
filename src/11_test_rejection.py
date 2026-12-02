import json

# -----------------------------
# LOAD REFERENCE PROFILE
# -----------------------------

with open("../results/reference_profile.json", "r") as file:
    reference = json.load(file)

reference_width = reference["width_cm"]
reference_height = reference["height_cm"]
reference_circularity = reference["circularity"]

# Prototype tolerance
tolerance = 0.05

# -----------------------------
# SIMULATED DEFECTIVE BOTTLE
# -----------------------------

# Simulate a bottle that is 10% wider
test_width = reference_width * 1.10

# Keep height and shape unchanged
test_height = reference_height
test_circularity = reference_circularity

# -----------------------------
# ACCEPTABLE RANGES
# -----------------------------

width_min = reference_width * (1 - tolerance)
width_max = reference_width * (1 + tolerance)

height_min = reference_height * (1 - tolerance)
height_max = reference_height * (1 + tolerance)

circularity_min = reference_circularity * (1 - tolerance)
circularity_max = reference_circularity * (1 + tolerance)

# -----------------------------
# CHECK CONDITIONS
# -----------------------------

width_ok = width_min <= test_width <= width_max
height_ok = height_min <= test_height <= height_max
shape_ok = circularity_min <= test_circularity <= circularity_max

# -----------------------------
# FINAL DECISION
# -----------------------------

if width_ok and height_ok and shape_ok:
    decision = "ACCEPT"
else:
    decision = "REJECT"

# -----------------------------
# DISPLAY RESULTS
# -----------------------------

print("================================")
print("DEFECTIVE BOTTLE TEST")
print("================================")

print()
print("Reference width:", round(reference_width, 2), "cm")
print("Test width:", round(test_width, 2), "cm")
print("Width status:", "PASS" if width_ok else "FAIL")

print()
print("Reference height:", round(reference_height, 2), "cm")
print("Test height:", round(test_height, 2), "cm")
print("Height status:", "PASS" if height_ok else "FAIL")

print()
print("Reference circularity:", round(reference_circularity, 4))
print("Test circularity:", round(test_circularity, 4))
print("Shape status:", "PASS" if shape_ok else "FAIL")

print()
print("================================")
print("FINAL DECISION:", decision)
print("================================")