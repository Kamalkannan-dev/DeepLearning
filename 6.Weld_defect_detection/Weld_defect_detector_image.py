import cv2
from ultralytics import YOLO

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

def draw_yolo_detections(input_image, result):
    """
    image  : OpenCV image
    result : results[0] from YOLO prediction

    returns annotated image
    """

    for box in result.boxes:

        cls_id = int(box.cls[0])
        conf = float(box.conf[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        label = f"{CLASS_NAMES[cls_id]} {conf:.2f}"
        color = CLASS_COLORS[cls_id]

        cv2.rectangle(
            input_image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            input_image,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return input_image

weld_model = YOLO("runs/detect/train/weights/best.pt")

# results = weld_model.predict(source="Test_bad_weld_image_4.jpg", conf=0.1)
#
# image = cv2.imread("Test_bad_weld_image_4.jpg")

# print("Boxes:", results[0].boxes)
# print("Number of boxes:", len(results[0].boxes))
# print(results[0].names)
# print(results[0].boxes.cls)
# print(results[0].boxes.conf)

# for box in results[0].boxes:
#     cls_id = int(box.cls[0])
#     conf = float(box.conf[0])
#
#     print(cls_id, conf)

results = weld_model.predict(
    source="Test_inputs",
    conf=0.1
)

for result in results:
    image_path = result.path

    image = cv2.imread(image_path)

    output = draw_yolo_detections(image, result)

    cv2.imshow("Prediction", output)
    cv2.waitKey(0)

cv2.destroyAllWindows()

cv2.imshow("Detection", output)
cv2.waitKey(0)
cv2.destroyAllWindows()