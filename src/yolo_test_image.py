from ultralytics import YOLO
import cv2

model = YOLO("src/runs/classify/train/weights/best.pt")

img = cv2.imread(r"D:\Industrial safety AI\industrial-danger-detection\data\train\danger\danger - a eperson fell down .png")

results = model(img)

print(results[0].probs)
