import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model(r"D:\Industrial safety AI\industrial-danger-detection\models\danger_classifier.h5")

img_path = r"D:\Industrial safety AI\industrial-danger-detection\data\train\danger\danger - a eperson fell down .png"  # put a new image here
img = cv2.imread(img_path)

img_resized = cv2.resize(img, (224, 224))
img_resized = img_resized / 255.0
img_resized = np.expand_dims(img_resized, axis=0)

prediction = model.predict(img_resized)[0][0]

if prediction > 0.5:
    print("⚠️ DANGER DETECTED")
else:
    print("✅ SAFE ENVIRONMENT")

cv2.imshow("Image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
