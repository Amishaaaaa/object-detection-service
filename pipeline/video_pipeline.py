"""Threaded real-time video pipeline.

A dedicated capture thread continuously reads frames from a video source
(webcam index or file path) and drops stale frames so the inference thread
always works on the freshest available frame instead of a growing backlog.
This decoupling of I/O-bound capture from CPU-bound inference is what lets
the pipeline sustain a high, stable FPS rather than being bottlenecked by
the slower of the two stages.
"""
import queue
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.detector import Detection, Detector


@dataclass
class FrameResult:
    frame: np.ndarray
    detections: list[Detection]
    inference_time_ms: float
    fps: float


class FPSCounter:
    """Exponential moving average FPS over recent frames."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self._avg_frame_time: float | None = None
        self._last_tick: float | None = None

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last_tick is not None:
            frame_time = now - self._last_tick
            self._avg_frame_time = (
                frame_time
                if self._avg_frame_time is None
                else self.alpha * frame_time + (1 - self.alpha) * self._avg_frame_time
            )
        self._last_tick = now
        if not self._avg_frame_time:
            return 0.0
        return 1.0 / self._avg_frame_time


class _CaptureThread(threading.Thread):
    def __init__(self, source, frame_queue: "queue.Queue[np.ndarray]"):
        super().__init__(daemon=True)
        self.source = source
        self.frame_queue = frame_queue
        self._stop_event = threading.Event()
        self.finished = threading.Event()

    def run(self) -> None:
        cap = cv2.VideoCapture(self.source)
        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                # Drop the stale frame if the consumer hasn't kept up, so we
                # always hand off the freshest frame available.
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.frame_queue.put(frame)
        finally:
            cap.release()
            self.finished.set()

    def stop(self) -> None:
        self._stop_event.set()


class VideoPipeline:
    """Runs detection over a video source (webcam index or file path)."""

    def __init__(self, source, detector: Detector | None = None):
        self.source = source
        self.detector = detector or Detector()
        self.frame_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=1)
        self.fps_counter = FPSCounter()

    def frames(self, max_frames: int | None = None):
        """Generator yielding a FrameResult for each processed frame.

        Stops when max_frames is reached, or -- for a finite source like a
        video file -- once capture has finished and the queue has drained.
        For a live/continuous source (e.g. a webcam), this simply runs until
        the caller stops iterating.
        """
        capture_thread = _CaptureThread(self.source, self.frame_queue)
        capture_thread.start()
        count = 0
        try:
            while max_frames is None or count < max_frames:
                try:
                    frame = self.frame_queue.get(timeout=0.5)
                except queue.Empty:
                    if capture_thread.finished.is_set():
                        break
                    continue
                start = time.perf_counter()
                detections = self.detector.detect(frame)
                inference_time_ms = (time.perf_counter() - start) * 1000
                fps = self.fps_counter.tick()
                yield FrameResult(frame, detections, inference_time_ms, fps)
                count += 1
        finally:
            capture_thread.stop()


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Draws bounding boxes + labels on a copy of the frame."""
    annotated = frame.copy()
    h, w = frame.shape[:2]
    for det in detections:
        ymin, xmin, ymax, xmax = det.box
        pt1 = (int(xmin * w), int(ymin * h))
        pt2 = (int(xmax * w), int(ymax * h))
        cv2.rectangle(annotated, pt1, pt2, (0, 255, 0), 2)
        label = f"{det.class_name}: {det.score:.2f}"
        cv2.putText(
            annotated, label, (pt1[0], max(pt1[1] - 8, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2,
        )
    return annotated
