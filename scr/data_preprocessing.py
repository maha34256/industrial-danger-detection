import os
import cv2

# Path to raw images
image_folder = "../data/raw/"

# Loop through images and display them
for img_name in os.listdir(image_folder):
    if img_name.endswith(".jpg") or img_name.endswith(".png"):
        img_path = os.path.join(image_folder, img_name)
        img = cv2.imread(img_path)
        if img is not None:
            cv2.imshow("Image", img)
            cv2.waitKey(500)  # Display each image for 500ms
cv2.destroyAllWindows()
# Note: Ensure that OpenCV is installed in your Python environment.