import os
import cv2
import random
import matplotlib.pyplot as plt
from ultralytics import YOLO

DATASET_PATH = r"C:\Users\z030703\HOPEAI\11.DeepLearning\weld_dataset\The Welding Defect Dataset\The Welding Defect Dataset"

TRAIN_IMAGES = os.path.join(DATASET_PATH, "train", "images")
TRAIN_LABELS = os.path.join(DATASET_PATH, "train", "labels")

TEST_IMAGES = os.path.join(DATASET_PATH, "test", "images")
TEST_LABELS = os.path.join(DATASET_PATH, "test", "labels")

CLASS_NAMES = {
    0: "Bad Welding",
    1: "Crack",
    2: "Excess Reinforcement",
    3: "Good Welding",
    4: "Porosity",
    5: "Spatters"
}

CLASS_COLORS = {
    0: (0, 0, 255),       # Red
    1: (255, 0, 0),       # Blue
    2: (0, 255, 255),     # Yellow
    3: (0, 255, 0),       # Green
    4: (255, 0, 255),     # Magenta
    5: (0, 165, 255)      # Orange
}

missing = []

for img_file in os.listdir(TRAIN_IMAGES):

    if img_file.lower().endswith((".jpg", ".jpeg", ".png")):

        label_file = os.path.splitext(img_file)[0] + ".txt"

        #Checking lable file with same name exists
        if not os.path.exists(
            os.path.join(TRAIN_LABELS, label_file)
        ):
            missing.append(img_file)

print("Missing labels:", len(missing))
print(TRAIN_IMAGES)

model = YOLO("yolov8n.pt")

results = model.train(
    data="data.yaml",
    epochs=20,
    imgsz=320,
    batch=8,
    device="cpu"
)