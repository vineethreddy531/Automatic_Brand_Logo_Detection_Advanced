from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
import shutil, os
from PIL import Image

app = FastAPI(title="Logo Detection API")

model = YOLO("yolov8n.pt")



@app.get("/")
def root():
    return {"status": "API running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    os.makedirs("temp", exist_ok=True)

    filename = file.filename.replace(" ", "_")
    path = os.path.join("temp", filename)

    # Save file
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    file.file.close()

    # Validate image
    try:
        Image.open(path)
    except:
        return {"error": "Invalid image file"}

    # Run detection
    results = model(path)[0]

    detections = []

    for box, cls, conf in zip(
        results.boxes.xyxy,
        results.boxes.cls,
        results.boxes.conf
    ):
        detections.append({
            "class": model.names[int(cls)],
            "confidence": float(conf),
            "box": [float(x) for x in box]
        })

    return {
        "total_detections": len(detections),
        "objects": detections
    }
