"""Add a Roboflow YOLOv8 export (boxes or polygons) to data/screws.

  python training/add_roboflow_source.py --src <unzipped export> --prefix d_ --keep 0,2 [--val_frac 0.15]

--keep: class ids that are screws/bolts (become class 0). Every other class (nuts, washers, ...)
is dropped from the labels, so those objects stay in the image as look-alike negatives.
If the export has a valid/test split it is used as validation; otherwise images are sorted by
name (Roboflow keeps capture order in names) and split by blocks of 20, so neighbouring frames
of one scene never land on both sides.
"""
import argparse, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from prepare_data import MAX_SIDE
from PIL import Image


def convert(img, lbl, out_img, out_lbl, stem, keep):
    out_img.mkdir(parents=True, exist_ok=True); out_lbl.mkdir(parents=True, exist_ok=True)
    im = Image.open(img).convert("RGB")
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE))
    im.save(out_img / f"{stem}.jpg", quality=90)
    lines = []
    for l in (lbl.read_text().split("\n") if lbl.exists() else []):
        q = l.split()
        if len(q) < 5 or int(float(q[0])) not in keep:
            continue
        v = list(map(float, q[1:]))
        if len(v) == 4:
            cx, cy, w, h = v
        else:
            xs, ys = v[0::2], v[1::2]
            x1, x2 = max(0.0, min(xs)), min(1.0, max(xs)); y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
            cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        if w <= 0 or h <= 0 or w > 0.9 or h > 0.9:
            continue
        lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    (out_lbl / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--prefix", required=True)
ap.add_argument("--keep", required=True); ap.add_argument("--out", default="data/screws")
ap.add_argument("--val_frac", type=float, default=0.15)
a = ap.parse_args()
keep = {int(k) for k in a.keep.split(",")}
src, out = Path(a.src), Path(a.out)
items = []
for split in ("train", "valid", "test"):
    for img in sorted((src / split / "images").glob("*")):
        if img.suffix.lower() in (".jpg", ".jpeg", ".png"):
            items.append((split, img))
has_val = any(s != "train" for s, _ in items)
if has_val:
    assign = {img: ("train" if s == "train" else "val") for s, img in items}
else:
    imgs = sorted(img for _, img in items)
    blocks = [imgs[i:i + 20] for i in range(0, len(imgs), 20)]
    random.Random(0).shuffle(blocks)
    n_val = max(1, round(len(blocks) * a.val_frac))
    assign = {img: ("val" if bi < n_val else "train") for bi, b in enumerate(blocks) for img in b}
n = {"train": [0, 0], "val": [0, 0]}
for s, img in items:
    dst = assign[img]
    lbl = img.parent.parent / "labels" / (img.stem + ".txt")
    k = convert(img, lbl, out / "images" / dst, out / "labels" / dst, a.prefix + img.stem[:60], keep)
    n[dst][0] += 1; n[dst][1] += k
print({s: {"images": v[0], "screw_boxes": v[1]} for s, v in n.items()})
