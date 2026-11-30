from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf
from ultralytics import YOLO

st.set_page_config(
    page_title="Aerial Object Classification & Detection",
    page_icon="🛸",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parent
CLS_MODEL_PATH = PROJECT_ROOT / "models" / "best_classifier.keras"
DET_MODEL_PATH = PROJECT_ROOT / "models" / "yolov8_best.pt"


@st.cache_resource
def load_models():
    cls_model = tf.keras.models.load_model(CLS_MODEL_PATH)
    det_model = YOLO(str(DET_MODEL_PATH)) if DET_MODEL_PATH.exists() else None
    return cls_model, det_model


cls_model, det_model = load_models()

# --- Sidebar ---
st.sidebar.title("Navigation & Settings")
mode = st.sidebar.radio(
    "Select Inference Mode",
    ["Image Classification (EfficientNetB0)", "Object Detection (YOLOv8n)", "Both (Classify + Detect)"]
)

conf_threshold = st.sidebar.slider(
    "YOLOv8 Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

st.sidebar.markdown("---")
st.sidebar.subheader("Model Benchmarks (Test Set)")
st.sidebar.markdown(
    """
    - **EfficientNetB0:** 98.14% Acc | 0.9787 F1
    - **MobileNetV2:** 97.67% Acc | 0.9727 F1
    - **Custom CNN:** 88.37% Acc | 0.8619 F1
    - **YOLOv8n:** 80.64% mAP@50
    """
)

# --- Main UI ---
st.title("Aerial Object Classification & Detection")
st.write("Upload an aerial image to classify whether the subject is a **Bird** or a **Drone**, and locate objects with **YOLOv8** bounding boxes.")

uploaded_file = st.file_uploader("Upload an aerial image (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])


def run_classification(pil_image: Image.Image):
    img_resized = pil_image.resize((224, 224))
    img_array = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)
    prob_drone = float(cls_model.predict(img_array, verbose=0)[0][0])

    if prob_drone >= 0.5:
        label = "Drone"
        confidence = prob_drone
    else:
        label = "Bird"
        confidence = 1.0 - prob_drone

    st.subheader("Classification Result")
    col_a, col_b = st.columns(2)
    col_a.metric("Predicted Class", label)
    col_b.metric("Confidence Score", f"{confidence:.2%}")
    st.progress(confidence)


def run_detection(pil_image: Image.Image, conf: float):
    st.subheader("YOLOv8 Object Detection Result")
    if det_model is None:
        st.warning("YOLOv8 weights (`models/yolov8_best.pt`) not found.")
        return

    results = det_model.predict(pil_image, conf=conf, imgsz=416, verbose=False)
    res = results[0]
    plotted_rgb = res.plot()[:, :, ::-1]  # Convert BGR to RGB
    st.image(plotted_rgb, caption="Detected Objects with Bounding Boxes", width="stretch")

    boxes = res.boxes
    if len(boxes) == 0:
        st.info("No objects detected above the selected confidence threshold.")
    else:
        detections = []
        for box in boxes:
            cls_id = int(box.cls[0])
            cls_name = res.names[cls_id].capitalize()
            score = float(box.conf[0])
            x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0]]
            detections.append({
                "Object": cls_name,
                "Confidence": f"{score:.2%}",
                "Bounding Box (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})"
            })
        st.dataframe(pd.DataFrame(detections), width="stretch", hide_index=True)


if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Uploaded Image")
        st.image(image, caption=f"{uploaded_file.name} ({image.size[0]}x{image.size[1]})", width="stretch")

    with col2:
        if mode == "Image Classification (EfficientNetB0)":
            run_classification(image)
        elif mode == "Object Detection (YOLOv8n)":
            run_detection(image, conf_threshold)
        else:
            run_classification(image)
            st.markdown("---")
            run_detection(image, conf_threshold)