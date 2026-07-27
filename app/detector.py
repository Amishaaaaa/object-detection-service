"""TFLite-based object detector (SSD MobileNet V1, quantized, trained on COCO).

Loaded once at process startup and reused across requests/frames -- this is
what keeps per-frame latency low enough for real-time throughput.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf

from app.labels import load_labels

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "detect.tflite"
DEFAULT_CONFIDENCE_THRESHOLD = 0.5


@dataclass
class Detection:
    class_name: str
    score: float
    box: tuple[float, float, float, float]  # (ymin, xmin, ymax, xmax), normalized 0-1


class Detector:
    def __init__(self, model_path: Path = MODEL_PATH, num_threads: int = 4):
        self.labels = load_labels()
        self.interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=num_threads)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        _, self.input_height, self.input_width, _ = self.input_details[0]["shape"]

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        import cv2

        resized = cv2.resize(frame, (self.input_width, self.input_height))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return np.expand_dims(rgb, axis=0).astype(self.input_details[0]["dtype"])

    def detect(
        self, frame: np.ndarray, confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    ) -> list[Detection]:
        """Runs inference on a single BGR frame (as read by OpenCV) and
        returns detections above the given confidence threshold."""
        input_tensor = self._preprocess(frame)
        self.interpreter.set_tensor(self.input_details[0]["index"], input_tensor)
        self.interpreter.invoke()

        boxes = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
        class_indices = self.interpreter.get_tensor(self.output_details[1]["index"])[0]
        scores = self.interpreter.get_tensor(self.output_details[2]["index"])[0]
        num_detections = int(self.interpreter.get_tensor(self.output_details[3]["index"])[0])

        detections = []
        for i in range(num_detections):
            score = float(scores[i])
            if score < confidence_threshold:
                continue
            # labelmap.txt has a "???" placeholder at index 0, so class indices
            # from the model are offset by +1 into the label list.
            label_index = int(class_indices[i]) + 1
            class_name = self.labels[label_index] if label_index < len(self.labels) else "unknown"
            ymin, xmin, ymax, xmax = boxes[i]
            detections.append(
                Detection(
                    class_name=class_name,
                    score=score,
                    box=(float(ymin), float(xmin), float(ymax), float(xmax)),
                )
            )
        return detections
