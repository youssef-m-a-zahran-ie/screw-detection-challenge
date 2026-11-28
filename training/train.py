"""Fine-tune a pretrained YOLO11n (COCO) on the screw set. CPU or GPU."""
import argparse
from ultralytics import YOLO
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/screws/data.yaml")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--device", default="cpu")
ap.add_argument("--name", default="screw_y11n")
ap.add_argument("--weights", default="yolo11n.pt", help="start point: COCO-pretrained yolo11n.pt or an earlier checkpoint")
a = ap.parse_args()
model = YOLO(a.weights)            # pretrained on COCO, AGPL-3.0 (Ultralytics)
model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
            workers=2, cache=False, patience=10, name=a.name, project="runs",
            degrees=10, fliplr=0.5, flipud=0.5, hsv_v=0.5, scale=0.5, mosaic=1.0, close_mosaic=3,
            plots=True, seed=0)
