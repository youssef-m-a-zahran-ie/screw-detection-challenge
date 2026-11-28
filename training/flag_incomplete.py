"""Flag source-B images whose labels look incomplete: the labeler model (trained on
source A only) finds a confident screw (conf >= 0.5) that no label covers.
Such images teach the detector to ignore real screws, so they are moved out of the
training split (they are listed in docs/dropped_incomplete.json)."""
import glob, json, os, shutil, sys
from ultralytics import YOLO
from PIL import Image

def inter(a, b): return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
def area(a): return (a[2] - a[0]) * (a[3] - a[1])

root = sys.argv[1] if len(sys.argv) > 1 else "data/screws"
m = YOLO("models/labeler_d1.pt")
dropped, kept = [], 0
for split in ("train", "val"):
    for p in sorted(glob.glob(f"{root}/images/{split}/b_*.jpg")):
        lp = p.replace("/images/", "/labels/")[:-4] + ".txt"
        W, H = Image.open(p).size
        gts = []
        for l in open(lp).read().split("\n"):
            q = l.split()
            if len(q) >= 5:
                cx, cy, w, h = map(float, q[1:5]); gts.append([(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H])
        r = m.predict(p, imgsz=640, conf=0.5, device="cpu", verbose=False)[0]
        miss = 0
        for b in r.boxes.xyxy.tolist():
            cover = max([inter(b, g) / min(area(b), area(g)) for g in gts] or [0])
            if cover < 0.3:
                miss += 1
        if miss:
            dropped.append({"image": os.path.basename(p), "split": split, "uncovered_confident_preds": miss})
            dst = f"{root}/dropped/{split}"
            os.makedirs(dst + "/images", exist_ok=True); os.makedirs(dst + "/labels", exist_ok=True)
            shutil.move(p, dst + "/images/"); shutil.move(lp, dst + "/labels/")
        else:
            kept += 1
print(json.dumps({"kept_B": kept, "dropped_B": len(dropped),
                  "dropped_train": sum(d["split"] == "train" for d in dropped),
                  "dropped_val": sum(d["split"] == "val" for d in dropped)}))
json.dump(dropped, open("docs/dropped_incomplete.json", "w"), indent=1)
