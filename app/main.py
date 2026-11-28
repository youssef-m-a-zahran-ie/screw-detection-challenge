"""Screw detector web app: FastAPI + ONNX Runtime, CPU only, fully offline."""
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from detector import ScrewDetector

HERE = Path(__file__).parent
MODEL_PATH = os.environ.get("MODEL_PATH", str(HERE.parent / "models" / "screw_yolo11n.onnx"))
IMGSZ = int(os.environ.get("IMGSZ", "640"))
CONF = float(os.environ.get("CONF", "0.35"))
MAX_BYTES = 40 * 1024 * 1024

detector = ScrewDetector(MODEL_PATH, imgsz=IMGSZ, threads=int(os.environ.get("THREADS", "2")))
lock = threading.Lock()  # two cores: run one image at a time so timings stay honest
app = FastAPI(title="Screw detector")


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/health")
def health():
    return {"ok": True, "model": Path(MODEL_PATH).name, "model_mb": round(detector.model_bytes / 1e6, 2),
            "imgsz": IMGSZ, "conf": CONF}


@app.post("/api/detect")
async def detect(file: UploadFile = File(...), conf: float = CONF):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File too large")
    with lock:
        t0 = time.perf_counter()
        try:
            im = detector.load(data)
        except Exception:
            raise HTTPException(400, "Not a readable JPEG/PNG image")
        decode_ms = (time.perf_counter() - t0) * 1e3
        dets, t = detector.detect(im, conf=conf)
    t["decode_ms"] = round(decode_ms, 1)
    # Reported "inference time" = everything after the upload arrives: decode + resize + model + NMS
    t["total_ms"] = round(decode_ms + t["inference_ms"], 1)
    return JSONResponse({"filename": file.filename, "count": len(dets), "detections": dets, "timings": t})
