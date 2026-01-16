from ultralytics import YOLO
import winsound   # ✅ REQUIRED FOR SOUND

# Load trained YOLO classification model
model = YOLO("runs/classify/train/weights/best.pt")

# Test image
img_path = r"data/val/danger/danger fire accident.png"

# Run prediction
results = model(img_path)

for r in results:
    probs = r.probs
    cls_id = probs.top1
    confidence = probs.top1conf
    label = model.names[cls_id]

    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2f}")

    if label == "danger" and confidence > 0.6:
        print("🚨 ALERT: DANGEROUS SITUATION DETECTED!")

        # 🔔 ALERT SOUND
        winsound.Beep(1200, 1500)  # frequency (Hz), duration (ms)

    else:
        print("✅ Environment looks SAFE")
