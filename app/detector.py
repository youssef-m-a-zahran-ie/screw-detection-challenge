"""ONNX Runtime screw detector: letterbox -> YOLO11n -> NMS, all in NumPy (no torch at inference)."""
import io
import os
import time

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 50_000_000  # 12 MP uploads are fine; refuse absurd files


class ScrewDetector:
    def __init__(self, model_path: str, imgsz: int = 640, threads: int = 2):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.imgsz = imgsz
        self.model_bytes = os.path.getsize(model_path)
        # warm-up so the first user image is not penalised by lazy initialisation
        self.session.run(None, {self.input_name: np.zeros((1, 3, imgsz, imgsz), np.float32)})

    # ---------- image loading ----------
    def load(self, data: bytes) -> Image.Image:
        im = Image.open(io.BytesIO(data))
        # JPEG "draft" mode decodes a 12 MP photo directly at 1/2, 1/4 or 1/8 scale:
        # far faster and lighter than decoding full size and resizing afterwards.
        if im.format == "JPEG":
            im.draft("RGB", (self.imgsz * 2, self.imgsz * 2))
        im = ImageOps.exif_transpose(im)  # phone photos: honour the orientation tag
        if im.mode != "RGB":
            im = im.convert("RGB")
        # PNGs have no draft mode: shrink by an integer factor first (cheap box filter),
        # so the final resize to the network input works on a small image.
        k = max(im.size) // (self.imgsz * 2)
        if k > 1:
            im = im.reduce(k)
        return im

    # ---------- pre / post ----------
    def _letterbox(self, im: Image.Image):
        w, h = im.size
        r = self.imgsz / max(w, h)
        nw, nh = round(w * r), round(h * r)
        canvas = Image.new("RGB", (self.imgsz, self.imgsz), (114, 114, 114))
        px, py = (self.imgsz - nw) // 2, (self.imgsz - nh) // 2
        canvas.paste(im.resize((nw, nh), Image.BILINEAR), (px, py))
        x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        return x, r, px, py

    @staticmethod
    def _nms(boxes, scores, iou_thr):
        x1, y1, x2, y2 = boxes.T
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
            order = order[1:][iou < iou_thr]
        return keep

    def detect(self, im: Image.Image, conf: float = 0.35, iou: float = 0.5):
        """Returns (detections in original-image pixels, timings in ms)."""
        t0 = time.perf_counter()
        x, r, px, py = self._letterbox(im)
        t1 = time.perf_counter()
        out = self.session.run(None, {self.input_name: x})[0][0]  # (5, 8400): cx, cy, w, h, score
        t2 = time.perf_counter()
        out = out.T
        scores = out[:, 4]
        m = scores >= conf
        out, scores = out[m], scores[m]
        dets = []
        W, H = im.size
        if len(out):
            cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
            boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
            boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / r
            boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / r
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H)
            for i in self._nms(boxes, scores, iou):
                b = boxes[i]
                dets.append({"box": [round(float(v), 1) for v in b],
                             "box_norm": [round(float(b[0] / W), 5), round(float(b[1] / H), 5),
                                          round(float(b[2] / W), 5), round(float(b[3] / H), 5)],
                             "score": round(float(scores[i]), 3)})
        t3 = time.perf_counter()
        timings = {"preprocess_ms": (t1 - t0) * 1e3, "model_ms": (t2 - t1) * 1e3,
                   "postprocess_ms": (t3 - t2) * 1e3, "inference_ms": (t3 - t0) * 1e3}
        return dets, {k: round(v, 1) for k, v in timings.items()}
