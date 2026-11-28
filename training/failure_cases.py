"""Run the shipped ONNX pipeline on the validation images, match predictions to ground truth
at IoU 0.5, and save the images with the most errors (docs/failures/*.jpg).
Green = ground truth, yellow = correct detection, red = false positive, magenta = missed screw."""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from detector import ScrewDetector


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/screw_yolo11n.onnx")
ap.add_argument("--val", default="data/screws/images/val")
ap.add_argument("--conf", type=float, default=0.35)
ap.add_argument("--out", default="docs/failures")
ap.add_argument("--n", type=int, default=6)
a = ap.parse_args()
det = ScrewDetector(a.model)
os.makedirs(a.out, exist_ok=True)
rows, TP, FP, FN = [], 0, 0, 0
for p in sorted(glob.glob(os.path.join(a.val, "*.jpg"))):
    im = Image.open(p).convert("RGB"); W, H = im.size
    gt = []
    lp = p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    for l in open(lp).read().split("\n"):
        q = l.split()
        if len(q) >= 5:
            cx, cy, w, h = map(float, q[1:5])
            gt.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    pr, _ = det.detect(im, conf=a.conf)
    used, fp, tp = set(), [], []
    for d in sorted(pr, key=lambda d: -d["score"]):
        best, bi = 0, -1
        for i, g in enumerate(gt):
            if i not in used and iou(d["box"], g) > best:
                best, bi = iou(d["box"], g), i
        if best >= 0.5:
            used.add(bi); tp.append(d)
        else:
            fp.append(d)
    fn = [g for i, g in enumerate(gt) if i not in used]
    TP += len(tp); FP += len(fp); FN += len(fn)
    rows.append((len(fp) + len(fn), p, gt, tp, fp, fn))
rows.sort(key=lambda r: -r[0])
for k, (err, p, gt, tp, fp, fn) in enumerate(rows[:a.n]):
    im = Image.open(p).convert("RGB"); d = ImageDraw.Draw(im); lw = max(2, max(im.size) // 300)
    for g in gt: d.rectangle(g, outline=(0, 200, 0), width=lw)
    for t in tp: d.rectangle(t["box"], outline=(255, 230, 0), width=lw)
    for f in fp: d.rectangle(f["box"], outline=(255, 0, 0), width=lw); d.text((f["box"][0], f["box"][1] - 12), f"FP {f['score']:.2f}", fill=(255, 0, 0))
    for g in fn: d.rectangle(g, outline=(255, 0, 255), width=lw)
    im.thumbnail((1280, 1280))
    im.save(os.path.join(a.out, f"{k+1:02d}_fp{len(fp)}_fn{len(fn)}_{Path(p).stem[:40]}.jpg"), quality=85)
res = {"conf": a.conf, "TP": TP, "FP": FP, "FN": FN,
       "precision": round(TP / max(1, TP + FP), 3), "recall": round(TP / max(1, TP + FN), 3)}
print(json.dumps(res))
json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
