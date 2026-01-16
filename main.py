from src.detection import detect_objects
from src.features import extract_features
import joblib
import winsound

# Load Decision Tree
dt_model = joblib.load("models/decision_tree.pkl")

# Test image
image_path = r"data/val/danger/danger fire accident.png"

# Step 1: Detect
detections = detect_objects(image_path)
print("Detections:", detections)

# Step 2: Features
features = extract_features(detections)
print("Features:", features)

# Step 3: Decision
decision = dt_model.predict([features])[0]
print("Decision:", decision)

# Step 4: Alert
if decision == "EMERGENCY":
    winsound.Beep(1500, 2000)
elif decision == "WARNING":
    winsound.Beep(1000, 1000)
else:
    print("✅ SAFE ENVIRONMENT")
