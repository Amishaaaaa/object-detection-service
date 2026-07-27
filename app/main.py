import base64
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.detector import Detector
from app.schemas import DetectionOut, DetectResponse, HealthResponse
from pipeline.video_pipeline import draw_detections

STATIC_DIR = Path(__file__).resolve().parent / "static"

_state: dict[str, Detector] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["detector"] = Detector()
    yield


app = FastAPI(title="Real-Time Object Detection Service", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded="detector" in _state)


@app.post("/detect", response_model=DetectResponse)
async def detect(file: UploadFile = File(...)) -> DetectResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    array = np.frombuffer(contents, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    detector = _state["detector"]
    start = time.perf_counter()
    detections = detector.detect(frame)
    inference_time_ms = (time.perf_counter() - start) * 1000

    annotated = draw_detections(frame, detections)
    ok, buffer = cv2.imencode(".png", annotated)
    annotated_b64 = base64.b64encode(buffer.tobytes()).decode("utf-8") if ok else ""

    return DetectResponse(
        detections=[
            DetectionOut(class_name=d.class_name, score=d.score, box=d.box) for d in detections
        ],
        inference_time_ms=inference_time_ms,
        annotated_image_base64=annotated_b64,
    )
