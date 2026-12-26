# Brain Tumor Detection Web App (YOLOv8 + FastAPI)

Full-stack computer vision web application that localizes brain tumor regions in MRI scans using a custom fine-tuned **YOLOv8n** object detection model (`6.5 MB`), served through a **FastAPI** backend with an interactive web interface.

> **Disclaimer:** Educational and research prototype trained on a single-class tumor localization dataset (0 healthy/background images in the validation split). Not clinically validated for medical diagnosis.

## Validation Results (25 Epochs, Tesla T4 GPU)
Evaluated with Ultralytics `val()` on the `brain-tumor.yaml` validation split (**121 MRI images, 123 tumor instances, 0 backgrounds**):

| Metric | Score | Percentage |
| --- | --- | --- |
| **Precision** | `0.9416` | 94.16% |
| **Recall** | `0.9593` | 95.93% |
| **mAP@50** | `0.9815` | 98.15% |
| **mAP@50-95** | `0.7413` | 74.13% |

### Model & Training Details
- **Architecture:** YOLOv8n (`yolov8n.pt` fine-tuned, fused: 73 layers, 3.13M parameters, 8.6 GFLOPs)
- **Weights Size:** `6.5 MB` (`models/best.pt`)
- **Training Setup:** 25 epochs, image size `640`, batch size `16`, Google Colab Tesla T4 (~5.5 min / `0.091 hrs`)
- **Inference Speed (Tesla T4):** 2.6 ms preprocess, **4.6 ms inference**, 0.2 ms postprocess per image (~7.4 ms total)
- **Environment:** Ultralytics `8.4.260`, PyTorch `2.14.1+cu130` (training)

## Features
- Drag-and-drop MRI image upload (`JPG`, `PNG`, `WEBP`, `BMP`)
- Adjustable confidence threshold slider
- Side-by-side original vs. annotated bounding-box output
- Inference latency readout, detection details, and result image download

## Project Structure
```text
BrainTumor-Detect-Web/
├── models/
│   └── best.pt          # Fine-tuned YOLOv8n weights (6.5 MB)
├── static/
│   └── index.html       # Frontend UI
├── app.py               # FastAPI server & inference pipeline
├── train.py             # YOLOv8n training script
├── requirements.txt     # Python dependencies
└── .gitignore
```

## API Endpoints
- `GET /` — Serves the web interface
- `GET /api/status` — Checks model readiness and metadata
- `POST /api/detect` — Runs tumor localization on an uploaded MRI image

## Tech Stack
- **Model & CV:** Python, Ultralytics YOLOv8, PyTorch, OpenCV, Pillow
- **Backend & Frontend:** FastAPI, Uvicorn, HTML5, CSS3, JavaScript

## Run Locally
```bash
git clone [https://github.com/laharipandey/BrainTumor-Detect-Web.git](https://github.com/laharipandey/BrainTumor-Detect-Web.git)
cd BrainTumor-Detect-Web

python -m venv venv
venv\Scripts\activate      # Windows (macOS/Linux: source venv/bin/activate)

pip install -r requirements.txt
uvicorn app:app --reload
```
Open **`http://127.0.0.1:8000`** in your browser.

<!-- Optional: upload screenshots to outputs/ and uncomment below
## Demo & Training Curves
![Web App Demo](outputs/web_demo.png)
![Training Curves](outputs/results.png)
-->
