import numpy as np
import pytest

from app.detector import Detection, Detector


@pytest.fixture(scope="module")
def detector() -> Detector:
    return Detector()


@pytest.fixture
def sample_frame() -> np.ndarray:
    rng = np.random.default_rng(seed=1)
    return rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)


def test_detect_returns_list_of_detections(detector: Detector, sample_frame: np.ndarray):
    detections = detector.detect(sample_frame, confidence_threshold=0.0)
    assert isinstance(detections, list)
    assert len(detections) > 0
    assert all(isinstance(d, Detection) for d in detections)


def test_detection_fields_are_well_formed(detector: Detector, sample_frame: np.ndarray):
    detections = detector.detect(sample_frame, confidence_threshold=0.0)
    for d in detections:
        assert isinstance(d.class_name, str) and d.class_name
        assert 0.0 <= d.score <= 1.0
        assert len(d.box) == 4


def test_higher_threshold_filters_more_detections(detector: Detector, sample_frame: np.ndarray):
    loose = detector.detect(sample_frame, confidence_threshold=0.0)
    strict = detector.detect(sample_frame, confidence_threshold=0.9)
    assert len(strict) <= len(loose)
