from pathlib import Path

import streamlit as st
from PIL import Image
from ultralytics import YOLO


MODEL_PATH = Path(__file__).parent / "best.pt"


@st.cache_resource
def load_model():
    """Load the trained YOLO model once per Streamlit server session."""
    return YOLO(MODEL_PATH)


def predict(image: Image.Image, confidence: float):
    """Run fracture detection and return the annotated image and detections."""
    model = load_model()
    result = model.predict(source=image, conf=confidence, verbose=False)[0]
    annotated_image = result.plot()[:, :, ::-1]  # YOLO returns BGR; Streamlit expects RGB.

    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            detections.append(
                {
                    "Class": result.names[class_id],
                    "Confidence": f"{float(box.conf[0].item()):.1%}",
                }
            )

    return annotated_image, detections


st.set_page_config(page_title="X-Ray Fracture Detection | YOLOv11", page_icon="🩻", layout="wide")

st.title("X-Ray Fracture Detection using YOLOv11")
st.caption("Upload an X-ray image to detect fractures with the trained YOLOv11 model.")

with st.sidebar:
    st.header("Prediction settings")
    confidence = st.slider("Confidence threshold", 0.01, 1.00, 0.25, 0.01)
    st.caption("Lower values can show weak predictions; higher values show only more confident detections.")

uploaded_file = st.file_uploader(
    "Choose an X-ray image", type=["jpg", "jpeg", "png"], help="Supported formats: JPG, JPEG, PNG"
)

if uploaded_file is None:
    st.info("Upload an X-ray image to start detection.")
else:
    image = Image.open(uploaded_file).convert("RGB")
    input_column, output_column = st.columns(2)

    with input_column:
        st.subheader("Input image")
        st.image(image, use_container_width=True)

    with output_column:
        st.subheader("Detection result")
        if st.button("Run detection", type="primary", use_container_width=True):
            with st.spinner("Analyzing the X-ray image..."):
                annotated_image, detections = predict(image, confidence)
            st.image(annotated_image, use_container_width=True)

            if detections:
                st.success(f"{len(detections)} fracture detection(s) found.")
                st.dataframe(detections, use_container_width=True, hide_index=True)
            else:
                st.warning("No fractures were detected at the selected confidence threshold.")

st.divider()
st.caption("Built with Streamlit, Ultralytics YOLOv11, and an X-ray fracture dataset.")
