import cv2
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

from imutils.video import VideoStream
import imutils
import time

face_model = cv2.dnn.readNet("face_detector/deploy.prototxt", "face_detector/res10_300x300_ssd_iter_140000.caffemodel")
mask_model = load_model("mask_detector.keras")

vs = VideoStream(src=0).start()
time.sleep(2.0)


def detect_face_and_mask(frame, face_model, mask_model):
    (h, w) = frame.shape[:2]

    #
    blob = cv2.dnn.blobFromImage(
        frame,
        scalefactor=1.0,
        size=(300, 300),  # --> resize to 300*300, face model expects this size
        mean=(104.0, 177.0, 123.0)  # --> Face model is trained with mean values of the colurs, preprocessing
    )

    face_model.setInput(blob)
    detections = face_model.forward()

    faces = []
    locs = []
    preds = []
    for i in range(0, detections.shape[2]):

        # confidence stored in 3rd index of the detection array
        # taking i-th detection and extracting confidence
        confidence = detections[0, 0, i, 2]

        if confidence > 0.5:
            # face position is stored in 3rd to 6th index of the detection array
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            face = frame[startY:endY, startX:endX]

            # mask detection model expects 224*224 size image and RGB image
            face = cv2.resize(face, (224, 224))
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

            face = img_to_array(face)
            face = preprocess_input(face)

            # --> adds a new dimension to the array, so that the shape of the array becomes (1, 224, 224, 3) which is expected by the model
            #face = np.expand_dims(face, axis=0)

            faces.append(face)
            locs.append((startX, startY,  endX, endY))

    #Mask prediction for all detected faces in the frame, if any
    if len(faces) > 0:
        #sending all the faces to the mask detection model for prediction in one go, instead of sending one by one
        faces = np.array(faces, dtype="float32")
        preds = mask_model.predict(faces, batch_size=32)

    return (locs, preds)

while True:
    # grab the frame from the threaded video stream and resize it
    # to have a maximum width of 400 pixels
    frame = vs.read()
    frame = imutils.resize(frame, width=400)

    (locs, preds) = detect_face_and_mask(frame, face_model, mask_model)

    for ((startX, startY, endX, endY), pred) in zip(locs, preds):
        (mask, withoutMask) = pred

        label = "Mask" if mask > withoutMask else "No Mask"
        color = (0, 255, 0) if label == "Mask" else (0, 0, 255)

        cv2.putText(frame, label, (startX, startY - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

    # show the output frame
    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF

    # if the `q` key was pressed, break from the loop
    if key == ord("q"):
        break

# do a bit of cleanup
cv2.destroyAllWindows()

vs.release()