import base64
import io
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = BASE_DIR / "models" / "best.pt"
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

app = FastAPI(title="Brain Tumor Detection Web App")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

model = YOLO(str(MODEL_PATH)) if MODEL_PATH.exists() else None


def to_data_url(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise ValueError("Image encoding failed.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")


@app.get("/")
def home():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/status")
def status():
    return {
        "ready": model is not None,
        "model": "YOLOv8n (best.pt)" if model else None,
    }


@app.post("/api/detect")
async def detect_tumor(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="models/best.pt dorakaledu. Mundhu train.py run chesi server restart cheyyi.",
        )

    filename = file.filename or "scan.jpg"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail="Only JPG, PNG, WEBP, or BMP photo upload cheyyi.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    if len(raw) > MAX_SIZE_BYTES:
        raise HTTPException(status_code=400, detail="Photo size 10 MB kanna thakkuva undali.")

    try:
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        raise HTTPException(status_code=400, detail="Valid image file read cheyyalekapoya.")

    conf = max(0.05, min(0.95, float(conf)))
    result = model.predict(source=img_bgr, conf=conf, imgsz=640, verbose=False)[0]
    annotated_bgr = result.plot()

    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            score = round(float(box.conf[0]) * 100, 1)
            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            detections.append({
                "label": result.names[cls_id],
                "confidence": score,
                "bbox": [x1, y1, x2, y2],
            })
    detections.sort(key=lambda d: d["confidence"], reverse=True)

    speed_ms = round(sum(result.speed.values()), 1) if result.speed else 0.0

    return {
        "filename": filename,
        "count": len(detections),
        "speed_ms": speed_ms,
        "detections": detections,
        "original_image": to_data_url(img_bgr),
        "annotated_image": to_data_url(annotated_bgr),
    }