from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent / "runs" / "detect" / "train" / "weights" / "best.pt"

CLASS_NAMES = {
    0: "Bad Welding",
    1: "Crack",
    2: "Excess Reinforcement",
    3: "Good Welding",
    4: "Porosity",
    5: "Spatters",
}

# BGR colors (OpenCV)
CLASS_COLORS = {
    0: (0, 0, 255),
    1: (255, 0, 0),
    2: (0, 255, 255),
    3: (0, 255, 0),
    4: (255, 0, 255),
    5: (0, 165, 255),
}


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


def draw_detections(image, result):
    for box in result.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))
        label = f"{CLASS_NAMES.get(cls_id, cls_id)} {conf:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, label, (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return image


def main():
    st.set_page_config(page_title="Weld Defect Detection", layout="wide")
    st.title("Weld Defect Detection")
    st.caption("Upload welding images to detect defects using the trained YOLO model.")

    conf = st.sidebar.slider("Confidence threshold", 0.01, 1.0, 0.10, 0.01)

    files = st.file_uploader(
        "Upload welding image(s)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
    )
    if not files:
        st.info("Please upload one or more images.")
        return

    model = load_model()

    for file in files:
        image = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            st.error(f"Could not read image: {file.name}")
            continue

        result = model.predict(source=image, conf=conf, verbose=False)[0]
        output = draw_detections(image.copy(), result)

        st.subheader(file.name)
        col1, col2 = st.columns(2)
        col1.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Input", width="stretch")
        col2.image(cv2.cvtColor(output, cv2.COLOR_BGR2RGB), caption="Detections", width="stretch")

        rows = [
            {"Class": CLASS_NAMES.get(int(b.cls[0]), int(b.cls[0])), "Confidence": round(float(b.conf[0]), 3)}
            for b in result.boxes
        ]
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch")
        else:
            st.warning("No detections at this confidence threshold.")

        ok, buf = cv2.imencode(".jpg", output)
        if ok:
            st.download_button("Download result", buf.tobytes(),
                               file_name=f"detected_{Path(file.name).stem}.jpg",
                               mime="image/jpeg", key=f"dl_{file.name}")
        st.divider()


if __name__ == "__main__":
    main()
