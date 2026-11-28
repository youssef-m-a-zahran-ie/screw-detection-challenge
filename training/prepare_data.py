"""Build the training/validation set from two public, licensed sources.

Sources (both cloned at a pinned commit, see README):
  A) "Counting Screws" v8, Roboflow Universe (capjamesg/counting-screws), CC BY 4.0
     -- mirrored in github.com/30002672/YOLO-V11-screw-detection @70dc239
  B) ScrewDetect raw+labels (Allen / socket-cap machine screws M4-M16 on desks,
     with washers, nuts, glasses, keys as distractors), MIT licence
     -- github.com/Abhishek8857/ScrewDetect @d3bcdd3

  C) "bolts-washers" v3, Roboflow Universe (screwdetector-zc07z/bolts-washers), MIT licence
     -- mirrored in github.com/3bsalam-1/Screw-Detector @9c604e2, data/raw
     Phone-style 1920x1080 photos of bolts and machine screws scattered on tables with
     washers, bottles and boxes around: the closest match to the brief's test scenes.
     Polygon labels -> boxes. Only class 0 (Bolt) is kept; washers and bottles stay
     unlabelled so they act as look-alike negatives.

All sets are merged into one class: 0 = screw.
Images are resized so the long side is <= MAX_SIDE to keep the repo small.

Split: Source A keeps its own train vs (valid+test) split.  Source B is split by
*capture sequence blocks* (20 consecutive frames) instead of random images, so
near-identical neighbouring frames never land on both sides (data leakage).
"""
import argparse, random, shutil
from pathlib import Path
from PIL import Image

MAX_SIDE = 1280
BLOCK = 20

def copy_pair(img, lbl, out_img_dir, out_lbl_dir, prefix):
    out_img_dir.mkdir(parents=True, exist_ok=True); out_lbl_dir.mkdir(parents=True, exist_ok=True)
    stem = prefix + img.stem
    im = Image.open(img).convert("RGB")
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE))
    im.save(out_img_dir / f"{stem}.jpg", quality=90)
    lines = []
    if lbl.exists():
        for l in lbl.read_text().split("\n"):
            p = l.split()
            if len(p) >= 5:
                lines.append("0 " + " ".join(p[1:5]))   # merge every class -> screw
    (out_lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

def copy_poly_pair(img, lbl, out_img_dir, out_lbl_dir, prefix, keep_class=0):
    """Source C stores polygons: class x1 y1 x2 y2 ... -> axis-aligned box of the polygon."""
    out_img_dir.mkdir(parents=True, exist_ok=True); out_lbl_dir.mkdir(parents=True, exist_ok=True)
    stem = prefix + img.stem
    im = Image.open(img).convert("RGB")
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE))
    im.save(out_img_dir / f"{stem}.jpg", quality=90)
    lines = []
    for l in (lbl.read_text().split("\n") if lbl.exists() else []):
        q = l.split()
        if len(q) < 5 or int(float(q[0])) != keep_class:
            continue
        v = list(map(float, q[1:]))
        if len(v) == 4:  # already a box
            cx, cy, w, h = v
        else:
            xs, ys = v[0::2], v[1::2]
            x1, x2 = max(0.0, min(xs)), min(1.0, max(xs)); y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
            cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        if w > 0.6 or h > 0.6 or w <= 0 or h <= 0:   # broken polygons in rotated copies
            continue
        lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    (out_lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def add_source_c(C, out):
    for split, dst in [("train", "train"), ("valid", "val"), ("test", "val")]:
        for img in sorted((C / split / "images").glob("*.jpg")):
            copy_poly_pair(img, C / split / "labels" / (img.stem + ".txt"),
                           out / "images" / dst, out / "labels" / dst, "c_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_a", required=True, help="path to 'Counting Screws.v8i.yolov11'")
    ap.add_argument("--src_b", required=True, help="path to ScrewDetect/data/processed/all")
    ap.add_argument("--src_c", default=None, help="path to Screw-Detector/data/raw (optional)")
    ap.add_argument("--out", default="data/screws")
    ap.add_argument("--val_frac_b", type=float, default=0.2)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists(): shutil.rmtree(out)
    A = Path(a.src_a)
    for split, dst in [("train", "train"), ("valid", "val"), ("test", "val")]:
        for img in sorted((A / split / "images").glob("*.jpg")):
            copy_pair(img, A / split / "labels" / (img.stem + ".txt"),
                      out / "images" / dst, out / "labels" / dst, "a_")
    B = Path(a.src_b)
    imgs = sorted((B / "images").glob("*.jpg"))
    groups = {}
    for img in imgs:
        seq = img.stem.rsplit("_", 1)[0] if img.stem.startswith("capture") else img.stem.rsplit("_", 1)[0]
        idx = int(img.stem.rsplit("_", 1)[1])
        groups.setdefault((seq, idx // BLOCK), []).append(img)
    keys = sorted(groups)
    random.Random(0).shuffle(keys)
    n_val = round(len(keys) * a.val_frac_b)
    val_keys = set(keys[:n_val])
    for k in keys:
        dst = "val" if k in val_keys else "train"
        for img in groups[k]:
            copy_pair(img, B / "labels" / (img.stem + ".txt"),
                      out / "images" / dst, out / "labels" / dst, "b_")
    if a.src_c:
        add_source_c(Path(a.src_c), out)
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: screw\n")
    for s in ("train", "val"):
        n = len(list((out / "images" / s).glob("*.jpg")))
        nb = sum(len(f.read_text().split("\n")) - 1 for f in (out / "labels" / s).glob("*.txt"))
        print(f"{s}: {n} images, {nb} boxes")

if __name__ == "__main__":
    main()
