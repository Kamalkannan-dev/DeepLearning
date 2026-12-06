from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input
)
import numpy as np
import cv2

print("[INFO] loading face mask detector model...")
model = load_model("mask_detector.keras")

image = load_img("image_test2.jpg", target_size=(224,224))
image = img_to_array(image)
image = preprocess_input(image)
image = np.expand_dims(image, axis=0)

preds = model.predict(image)
preds = np.argmax(preds)

outputs = {0: "With Mask", 1: "No Mask"}

print(outputs[preds])