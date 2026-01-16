from ultralytics import YOLO

# Load YOLO detection model
model = YOLO("yolov8n.pt")

def detect_objects(image_path):
    results = model(image_path)

    detections = []
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls)
            label = model.names[cls_id]
            conf = float(box.conf)
            detections.append((label, conf))

    return detections
