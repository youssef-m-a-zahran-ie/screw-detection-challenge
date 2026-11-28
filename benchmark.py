"""Benchmark the packaged pipeline on a folder of images: average latency (first image
excluded as warm-up) and peak resident memory of this process.

  python benchmark.py --images path/to/folder [--model models/screw_yolo11n.onnx]
"""
import argparse, glob, os, resource, statistics, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "app"))
from detector import ScrewDetector

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True)
ap.add_argument("--model", default="models/screw_yolo11n.onnx")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
paths = sorted(p for p in glob.glob(os.path.join(a.images, "**", "*"), recursive=True)
               if p.lower().endswith((".jpg", ".jpeg", ".png")))
det = ScrewDetector(a.model, imgsz=a.imgsz, threads=a.threads)
times, counts = [], []
for p in paths:
    data = open(p, "rb").read()
    t0 = time.perf_counter()
    im = det.load(data)
    d, _ = det.detect(im)
    times.append((time.perf_counter() - t0) * 1e3); counts.append(len(d))
rest = times[1:] or times
peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(f"images: {len(paths)}  screws found: {sum(counts)}")
print(f"latency ms (decode+resize+model+NMS, first excluded): mean {statistics.mean(rest):.1f}  "
      f"median {statistics.median(rest):.1f}  max {max(rest):.1f}")
print(f"peak RSS of this process: {peak_mb:.0f} MB   model file: {os.path.getsize(a.model)/1e6:.2f} MB")
