"""Export the trained weights to ONNX (FP32) for ONNX Runtime on CPU."""
import argparse, shutil
from ultralytics import YOLO
ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="runs/detect/runs/screw_y11n/weights/best.pt")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--out", default="models/screw_yolo11n.onnx")
a = ap.parse_args()
path = YOLO(a.weights).export(format="onnx", imgsz=a.imgsz, opset=17, simplify=True, dynamic=False, nms=False)
shutil.copy(path, a.out)
print("saved", a.out)
