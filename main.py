import cv2
from ultralytics import YOLO
import joblib
from playsound import playsound

# Import helper function
from src.utils import extract_features

# ----------------------------
# Load models
# ----------------------------
yolo_model = YOLO("src/runs/classify/train/weights/best.pt")
decision_model = joblib.load("models/safety_decision_tree.pkl")

# ----------------------------
# Input image (change path if needed)
# ----------------------------
image_path = r"D:\Industrial safety AI\industrial-danger-detection\data\train\danger\danger - a eperson fell down .png"
image = cv2.imread(image_path)

if image is None:
    print("❌ Image not found!")
    exit()

# ----------------------------
# Step 1: YOLO Classification
# ----------------------------
yolo_results = yolo_model(image)

# ----------------------------
# Step 2: Feature Extraction
# ----------------------------
features = extract_features(yolo_results)

# ----------------------------
# Step 3: Decision Tree Prediction
# ----------------------------
prediction = decision_model.predict([features])[0]

# ----------------------------
# Step 4: Action
# ----------------------------
if prediction == 1:
    print("🚨 DANGER DETECTED! ALERT SENT TO MANAGEMENT 🚨")
    playsound("alert.wav")
else:
    print("✅ ENVIRONMENT IS SAFE")
