from pydantic import BaseModel, ConfigDict


class DetectionOut(BaseModel):
    class_name: str
    score: float
    box: tuple[float, float, float, float]


class DetectResponse(BaseModel):
    detections: list[DetectionOut]
    inference_time_ms: float
    annotated_image_base64: str


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
