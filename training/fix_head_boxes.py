"""Model-assisted label fix for source B (ScrewDetect).

Problem found while inspecting the data: source B boxes only the *head* of screws lying
on their side, while source A (and this task's definition) boxes the whole screw
(head + shank).  Mixing both teaches the model two conventions.

Fix: a "labeler" model trained only on source A predicts whole-screw boxes on the
source-B images.  A source-B head box is replaced by a predicted box when
  * at least 70 % of the head box lies inside the predicted box, and
  * the predicted box is clearly larger (>= 1.5x the area), i.e. it adds the shank.
Head boxes of upright screws (where the head is all you see) have no larger match and
stay as they are.  Nothing is added. Where an expanded box now duplicates another box of the same
screw (IoU >= 0.6), only one is kept.  Samples were checked visually afterwards
(docs/relabel_samples.jpg).
"""
import argparse, glob, json, os
from ultralytics import YOLO
from PIL import Image


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(a):
    return (a[2] - a[0]) * (a[3] - a[1])


ap = argparse.ArgumentParser()
ap.add_argument("--labeler", required=True)
ap.add_argument("--root", default="data/screws")
ap.add_argument("--conf", type=float, default=0.3)
a = ap.parse_args()
m = YOLO(a.labeler)
stats = {"images": 0, "boxes": 0, "expanded": 0}
changes = []
for split in ("train", "val"):
    for p in sorted(glob.glob(f"{a.root}/images/{split}/b_*.jpg")):
        lp = p.replace("/images/", "/labels/")[:-4] + ".txt"
        W, H = Image.open(p).size
        gts = []
        for l in open(lp).read().split("\n"):
            q = l.split()
            if len(q) >= 5:
                cx, cy, w, h = map(float, q[1:5])
                gts.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
        if not gts:
            continue
        r = m.predict(p, imgsz=640, conf=a.conf, device="cpu", verbose=False)[0]
        preds = [(b.tolist(), float(s)) for b, s in zip(r.boxes.xyxy, r.boxes.conf)]
        out, n_exp = [], 0
        for g in gts:
            best = None
            for pb, s in preds:
                if inter(g, pb) / max(area(g), 1e-9) >= 0.7 and area(pb) >= 1.5 * area(g):
                    if best is None or s > best[1]:
                        best = (pb, s)
            if best:
                g = best[0]; n_exp += 1
            x1, y1, x2, y2 = [max(0, v) for v in g]
            x2, y2 = min(W, x2), min(H, y2)
            out.append(f"0 {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
        # an expanded box can coincide with a box that already covered the same screw
        # (source B sometimes boxes the head and a socket/end of one screw separately):
        # keep one box per screw
        kept = []
        for line in out:
            c = [float(v) for v in line.split()[1:]]
            b = [c[0] - c[2] / 2, c[1] - c[3] / 2, c[0] + c[2] / 2, c[1] + c[3] / 2]
            if all(inter(b, k) / (area(b) + area(k) - inter(b, k) + 1e-12) < 0.6 for k, _ in kept):
                kept.append((b, line))
        stats["duplicates_removed"] = stats.get("duplicates_removed", 0) + len(out) - len(kept)
        out = [line for _, line in kept]
        open(lp, "w").write("\n".join(out) + "\n")
        stats["images"] += 1; stats["boxes"] += len(gts); stats["expanded"] += n_exp
        if n_exp:
            changes.append(p)
print(json.dumps(stats))
os.makedirs("docs", exist_ok=True)
json.dump({**stats, "changed_images": changes}, open("docs/relabel_stats.json", "w"), indent=1)
