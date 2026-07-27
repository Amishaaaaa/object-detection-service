import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def sample_image_bytes() -> bytes:
    rng = np.random.default_rng(seed=2)
    frame = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", frame)
    assert ok
    return buffer.tobytes()


def test_health(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_detect_returns_detections_and_annotated_image(client: TestClient, sample_image_bytes: bytes):
    res = client.post(
        "/detect",
        files={"file": ("sample.jpg", sample_image_bytes, "image/jpeg")},
    )
    assert res.status_code == 200
    body = res.json()
    assert "detections" in body
    assert isinstance(body["detections"], list)
    assert body["inference_time_ms"] > 0
    assert len(body["annotated_image_base64"]) > 0


def test_detect_rejects_non_image_file(client: TestClient):
    res = client.post(
        "/detect",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert res.status_code == 400
