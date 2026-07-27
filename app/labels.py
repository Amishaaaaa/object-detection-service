"""Loads the COCO label map shipped with the pretrained TFLite model."""
from pathlib import Path

LABELMAP_PATH = Path(__file__).resolve().parent.parent / "model" / "labelmap.txt"


def load_labels(path: Path = LABELMAP_PATH) -> list[str]:
    with open(path, "r") as f:
        return [line.strip() for line in f.readlines()]
