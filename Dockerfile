# Multi-arch: builds on linux/arm64 (reviewer's Apple M2) and linux/amd64.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 THREADS=2 IMGSZ=640 CONF=0.35

WORKDIR /srv
COPY app/requirements.txt /srv/app/requirements.txt
RUN pip install --no-cache-dir -r /srv/app/requirements.txt

COPY app /srv/app
COPY models/screw_yolo11n.onnx /srv/models/screw_yolo11n.onnx

EXPOSE 8000
WORKDIR /srv/app
# one worker: 2 CPUs and 1 GB RAM; model weights are inside the image, no network needed
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
