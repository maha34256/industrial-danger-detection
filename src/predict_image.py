from ultralytics import YOLO
import joblib
from playsound import playsound
from utils import extract_features
import cv2

yolo_model = YOLO("src/runs/classify/train/weights/best.pt")
dt_model = joblib.load("models/safety_decision_tree.pkl")

img = cv2.imread("data/val/danger/danger fire accident.png")

yolo_result = yolo_model(img)
features = extract_features(yolo_result)

decision = dt_model.predict([features])[0]

if decision == 1:
    print("🚨 EMERGENCY DETECTED")
    playsound("alert.wav")
else:
    print("✅ SAFE ENVIRONMENT")
