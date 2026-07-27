FROM python:3.10-slim

# libgl1/libglib2.0-0 are runtime deps of opencv-python-headless for image
# decoding; without them cv2 import fails on slim base images.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app app
COPY pipeline pipeline
COPY model model
COPY scripts scripts

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
