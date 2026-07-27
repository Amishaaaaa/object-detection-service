"""Downloads the pretrained COCO SSD MobileNet V1 (quantized) TFLite model
from TensorFlow's official model storage and unpacks it into model/.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/models/tflite/"
    "coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip"
)
MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    print(f"Downloading {MODEL_URL} ...")
    with urllib.request.urlopen(MODEL_URL) as response:
        data = response.read()

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
        print(f"Archive contents: {names}")
        zf.extractall(MODEL_DIR)

    tflite_files = list(MODEL_DIR.glob("*.tflite"))
    label_files = list(MODEL_DIR.glob("*labelmap*"))
    print(f"Model files: {tflite_files}")
    print(f"Label files: {label_files}")
    print("Done.")


if __name__ == "__main__":
    main()
