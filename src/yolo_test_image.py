from ultralytics import YOLO
import cv2

# Load YOLOv8 pretrained DETECTION model
model = YOLO("yolov8n.pt")

# Path to test image
img_path = r"D:\Industrial safety AI\industrial-danger-detection\data\train\danger\danger - a eperson fell down .png"

img = cv2.imread(img_path)

if img is None:
    print("Image not found")
    exit()

# Run detection
results = model(img)

# Print detected objects
for r in results:
    for box in r.boxes:
        cls_id = int(box.cls)
        conf = float(box.conf)
        print(model.names[cls_id], conf)
