from ultralytics import YOLO

# Load YOLOv8 classification model
model = YOLO("yolov8n-cls.pt")

# Train on your dataset
model.train(
    data="data",
    epochs=20,
    imgsz=224,
    batch=8
)
