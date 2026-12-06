import cv2
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

face_model = cv2.dnn.readNet("face_detector/deploy.prototxt", "face_detector/res10_300x300_ssd_iter_140000.caffemodel")
mask_model = load_model("mask_detector.keras")

image = cv2.imread("multi_images_3.jpg")
original_image = image.copy()
(h , w) = image.shape[:2]

#
blob = cv2.dnn.blobFromImage(
    image,
    scalefactor=1.0,
    size=(300, 300), #--> resize to 300*300, face model expects this size
    mean=(104.0, 177.0, 123.0) #--> Face model is trained with mean values of the colurs, preprocessing
)

face_model.setInput(blob)
detections = face_model.forward()

#(1,1,200,7)
# 200 detections each detection has 7 entries[image_id, class_id, confidence_level, 4 positions(rectangle)]
print(detections.shape)

for i in range(0, detections.shape[2]):

    #confidence stored in 3rd index of the detection array
    #taking i-th detection and extracting confidence
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:

        #face position is stored in 3rd to 6th index of the detection array
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")

        face = image[startY:endY, startX:endX]

        # mask detection model expects 224*224 size image and RGB image
        face = cv2.resize(face, (224, 224))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        face = img_to_array(face)
        face = preprocess_input(face)

        # --> adds a new dimension to the array, so that the shape of the array becomes (1, 224, 224, 3) which is expected by the model
        face = np.expand_dims(face, axis=0)

        (mask, withoutMask) = mask_model.predict(face)[0]

        if mask > withoutMask:
            label = "With Mask"
            color = (0, 255, 0) # green
        else:
            label = "No Mask"
            color = (0, 0, 255) # red

        # include the probability in the label
        label = "{}: {:.2f}%".format(label, max(mask, withoutMask) * 100)

        # display the label and bounding box rectangle on the output
        # frame
        cv2.putText(image, label, (startX, startY - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        cv2.rectangle(image, (startX, startY), (endX, endY), color, 2)

# show the output
cv2.imshow("Output", image)
cv2.waitKey(0)
