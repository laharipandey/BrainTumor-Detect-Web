from pathlib import Path
import shutil
from ultralytics import YOLO

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# Train YOLOv8n on Ultralytics Brain Tumor dataset (auto-downloads 4.06 MB zip)
model = YOLO("yolov8n.pt")
model.train(
    data="brain-tumor.yaml",
    epochs=25,       # Laptop CPU slow unte 10 petti try cheyyi
    imgsz=640,
    batch=16,
    project="runs_tumor",
    name="yolov8n_tumor",
)

# Copy best weights to models/best.pt
best_dst = MODELS_DIR / "best.pt"
shutil.copy(model.trainer.best, best_dst)
print(f"\nSaved model -> {best_dst}")

# Print validation metrics (README & resume lo use cheyyadaniki)
metrics = YOLO(str(best_dst)).val(data="brain-tumor.yaml", imgsz=640)
print(f"Precision : {metrics.box.mp:.4f}")
print(f"Recall    : {metrics.box.mr:.4f}")
print(f"mAP@50    : {metrics.box.map50:.4f}")
print(f"mAP@50-95 : {metrics.box.map:.4f}")