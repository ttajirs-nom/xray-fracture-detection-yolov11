# X-Ray Fracture Detection using YOLOv11

## Live Demo

[Open the live X-Ray Fracture Detection app](https://xray-fracture-detection-yolov11.streamlit.app/)

This project fine-tunes a YOLOv11 model to detect fractures in X-ray images. The deployed Streamlit application lets users upload an X-ray image, run inference, and view annotated detection results with confidence scores.

## Features

- Fracture detection from X-ray images using a trained YOLOv11 model
- Image upload support for JPG, JPEG, and PNG files
- Adjustable confidence threshold
- Annotated bounding boxes and a detection summary table
- Web interface built with Streamlit

## Project Structure

```text
.
├── app.py              # Streamlit frontend and YOLO inference backend
├── best.pt             # Fine-tuned YOLOv11 model weights
├── requirements.txt    # Python dependencies for local use and deployment
└── README.md
```

## Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/ttajirs-nom/xray-fracture-detection.git
   cd xray-fracture-detection
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the application:

   ```bash
   streamlit run app.py
   ```

5. Open the local URL shown in the terminal, usually `http://localhost:8501`.

## Deployment

The application is ready for deployment on Streamlit Community Cloud. Select this repository, the `main` branch, and `app.py` as the entry-point file.

## Technologies

- Python
- Ultralytics YOLOv11
- Streamlit
- OpenCV
- Pillow
