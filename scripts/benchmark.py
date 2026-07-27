"""Benchmarks the real-time detection pipeline.

Measures sustained inference throughput of the TensorFlow-backed detector by
feeding it a continuous stream of frames as fast as it can consume them (this
is what "frames per second" means for a real-time inference service -- how
many frames/sec the model can sustain, not how fast a video file plays back).

Frames are generated synthetically so this runs the same in headless/CI
environments with no camera or video file dependency.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.detector import Detector  # noqa: E402

WIDTH, HEIGHT = 640, 480
NUM_FRAMES = 200


def generate_frames(num_frames: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed=42)
    return [rng.integers(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8) for _ in range(num_frames)]


def main() -> None:
    print(f"Generating {NUM_FRAMES} synthetic {WIDTH}x{HEIGHT} frames ...")
    frames = generate_frames(NUM_FRAMES)

    print("Loading detector (TFLite SSD MobileNet V1, COCO) ...")
    detector = Detector()

    # Warm up (first invoke includes graph setup overhead, not representative
    # of steady-state throughput).
    detector.detect(frames[0])

    print("Running sustained inference benchmark ...")
    inference_times = []
    start = time.perf_counter()
    for frame in frames:
        t0 = time.perf_counter()
        detector.detect(frame)
        inference_times.append((time.perf_counter() - t0) * 1000)
    total_time = time.perf_counter() - start

    measured_fps = len(frames) / total_time
    avg_inference_ms = sum(inference_times) / len(inference_times)
    p95_inference_ms = sorted(inference_times)[int(len(inference_times) * 0.95)]

    print("\n--- Benchmark results ---")
    print(f"Frames processed:       {len(frames)}")
    print(f"Total wall time:        {total_time:.2f}s")
    print(f"Measured throughput:    {measured_fps:.1f} FPS")
    print(f"Avg inference latency:  {avg_inference_ms:.2f} ms/frame")
    print(f"p95 inference latency:  {p95_inference_ms:.2f} ms/frame")
    print(f"Target: >= 25 FPS -> {'PASS' if measured_fps >= 25 else 'FAIL'}")


if __name__ == "__main__":
    main()
