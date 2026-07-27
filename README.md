# Real-Time Object Detection Service

A real-time object detection inference service built with a TensorFlow-backed
model (SSD MobileNet V1, quantized, trained on COCO), OpenCV, and FastAPI.
Includes a threaded, low-latency video pipeline for live camera/video streams
and a REST API for single-image detection.

## Architecture

```
Live video source (webcam / file)
  -> capture thread (OpenCV) -> 1-slot queue (drops stale frames)
  -> inference thread: TFLite interpreter (SSD MobileNet V1, COCO, 4 threads)
  -> draw bounding boxes -> rolling FPS counter

Single-image REST use case:
client -> FastAPI (/detect) -> decode image -> detector.detect() -> annotated
          PNG (base64) + detections JSON + inference latency
```

- **Model**: SSD MobileNet V1 (quantized), pretrained on COCO, downloaded from
  TensorFlow's official model storage. Loaded once via `tf.lite.Interpreter`
  and reused across every frame/request (no per-call model loading).
- **Real-time pipeline** (`pipeline/video_pipeline.py`): a dedicated capture
  thread continuously reads frames and drops stale ones from a 1-slot queue,
  so the inference thread always processes the *freshest* frame instead of
  falling behind a backlog. This decouples slow/blocking I/O (frame capture)
  from CPU-bound inference — the key idea behind sustaining real-time
  throughput rather than being bottlenecked by the slower stage.
- **API** (`app/main.py`): FastAPI app with `/detect` (image upload ->
  annotated image + detections + latency) and `/health`.

## Project layout

```
app/            FastAPI app, detector (TFLite wrapper), label map, static UI
pipeline/       Threaded real-time video capture + inference pipeline
scripts/        Model download script, FPS benchmark
model/          Downloaded detect.tflite + labelmap.txt (COCO, ~4MB)
tests/          pytest suite (detector output + API endpoints)
Dockerfile      API container image
docker-compose.yml
```

## Measured performance

Benchmarked locally on an Apple Silicon (arm64) CPU, no GPU, via
`scripts/benchmark.py` (200 synthetic 640x480 frames run through the full
detector, model already warmed up):

```
Frames processed:       200
Total wall time:        0.93s
Measured throughput:    215.3 FPS
Avg inference latency:  4.64 ms/frame
p95 inference latency:  8.59 ms/frame
Target: >= 25 FPS -> PASS
```

These are real numbers from running the benchmark script on this machine, not
projected/estimated figures — re-run `scripts/benchmark.py` to reproduce them
on your own hardware (results will vary by CPU).

Note on "distributed compute": the pipeline is multi-threaded and the TFLite
interpreter runs with multiple CPU threads (`num_threads=4`), which is what
lets a single machine sustain well above 25 FPS on CPU alone. This project
does not implement a literal multi-machine/cluster deployment — it uses
concurrency across CPU cores on one host.

## Running locally with Docker

```bash
docker compose up --build
```

Then:

```bash
curl localhost:8000/health
# {"status":"ok","model_loaded":true}

curl -X POST localhost:8000/detect \
  -F "file=@/path/to/some/image.jpg"
# {"detections":[...],"inference_time_ms":...,"annotated_image_base64":"..."}
```

Or open `http://localhost:8000` in a browser to upload an image and see the
annotated result.

## Running locally without Docker

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python scripts/download_model.py   # fetches model/detect.tflite + labelmap.txt
uvicorn app.main:app --reload
```

## Running the video pipeline directly (webcam or video file)

```python
from pipeline.video_pipeline import VideoPipeline, draw_detections
import cv2

pipeline = VideoPipeline(source=0)  # 0 = default webcam, or a file path
for result in pipeline.frames():
    annotated = draw_detections(result.frame, result.detections)
    cv2.putText(annotated, f"FPS: {result.fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Detections", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
```

## Running tests

```bash
source venv/bin/activate
pip install -r requirements.txt
python scripts/download_model.py
pytest tests/ -v
```

## Running the benchmark

```bash
source venv/bin/activate
python scripts/benchmark.py
```
