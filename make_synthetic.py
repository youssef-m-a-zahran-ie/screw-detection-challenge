"""Copy-paste synthetic images (in the spirit of Ghiasi et al., "Simple Copy-Paste", CVPR 2021).

Why: v2 still missed screws in product-style photos (screws upright on white, catalog grids,
large close-ups). None of the real sources look like that. Real screws, bolts, nuts and washers
are cut out of the polygon-labelled sources (C, D, F) and pasted on new backgrounds:

  * scatter   - 2..25 parts at random angles on a plain, gradient, wood-like or dark surface
  * catalog   - rows of upright parts on white, like a product sheet
  * close-up  - 1..3 large parts filling much of the frame

Screws and bolts get a box (the box of the pasted, rotated mask); nuts and washers are pasted
without a box, as negatives. A screw that ends up mostly hidden (< 45 % visible) loses its box.
Colour jitter gives zinc, black-oxide and brass looks; a soft shadow is drawn under each part.

  python training/make_synthetic.py --out data/synth --n 1200
"""
import argparse, glob, math, os, random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance, ImageOps

SOURCES = [  # (image glob, label dir rule, {class: 'screw'|'neg'})
    ("/home/claude/newdata/logesh/train/images/*.jpg", {0: "screw", 2: "screw", 1: "neg"}),
    ("/home/claude/probe/d4/data/raw/train/images/*.jpg", {0: "screw", 2: "neg"}),
    ("/home/claude/newdata/zians/train/images/*.jpg", {1: "screw", 0: "neg"}),
]


def load_cutouts(max_per_kind=2500, seed=0):
    rnd = random.Random(seed)
    cut = {"screw": [], "neg": []}
    for pattern, cmap in SOURCES:
        paths = sorted(glob.glob(pattern)); rnd.shuffle(paths)
        for p in paths:
            lp = p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            if not os.path.exists(lp):
                continue
            im = None
            for line in open(lp).read().split("\n"):
                q = line.split()
                if len(q) < 11:          # polygons only (>= 5 points)
                    continue
                c = int(float(q[0]))
                kind = cmap.get(c)
                if kind is None or len(cut[kind]) >= max_per_kind:
                    continue
                if im is None:
                    im = Image.open(p).convert("RGB"); W, H = im.size
                pts = [(float(q[i]) * W, float(q[i + 1]) * H) for i in range(1, len(q) - 1, 2)]
                xs, ys = [a for a, _ in pts], [b for _, b in pts]
                x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(math.ceil(max(xs))), int(math.ceil(max(ys)))
                if x2 - x1 < 18 or y2 - y1 < 18 or (x2 - x1) > 0.7 * W or (y2 - y1) > 0.7 * H:
                    continue
                mask = Image.new("L", (W, H), 0)
                ImageDraw.Draw(mask).polygon(pts, fill=255)
                crop = im.crop((x1, y1, x2, y2)).convert("RGBA")
                m = mask.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(0.8))
                if np.asarray(m).mean() < 25:
                    continue
                crop.putalpha(m)
                cut[kind].append(crop)
    return cut


def background(size, rnd):
    W, H = size
    kind = rnd.choice(["white", "white", "gray", "gradient", "dark", "wood", "fabric", "color"])
    if kind == "white":
        base = np.full((H, W, 3), rnd.randint(225, 255), np.float32)
    elif kind == "gray":
        base = np.full((H, W, 3), rnd.randint(110, 200), np.float32)
    elif kind == "dark":
        base = np.full((H, W, 3), rnd.randint(10, 60), np.float32)
    elif kind == "color":
        base = np.zeros((H, W, 3), np.float32) + np.array([rnd.randint(60, 230) for _ in range(3)], np.float32)
    elif kind == "gradient":
        a = np.array([rnd.randint(120, 255) for _ in range(3)], np.float32)
        b = np.array([rnd.randint(30, 200) for _ in range(3)], np.float32)
        t = np.linspace(0, 1, H)[:, None, None] if rnd.random() < .5 else np.linspace(0, 1, W)[None, :, None]
        base = a * (1 - t) + b * t + np.zeros((H, W, 3), np.float32)
    elif kind == "wood":
        c = np.array([rnd.randint(150, 220), rnd.randint(100, 160), rnd.randint(50, 110)], np.float32)
        y = np.arange(H)[:, None]; x = np.arange(W)[None, :]
        grain = np.sin((y + 6 * np.sin(x / rnd.uniform(30, 90))) / rnd.uniform(3, 9)) * rnd.uniform(8, 22)
        base = c + grain[..., None] + np.zeros((H, W, 3), np.float32)
    else:  # fabric / paper noise
        base = np.full((H, W, 3), rnd.randint(60, 230), np.float32)
    noise = np.random.default_rng(rnd.randint(0, 1 << 30)).normal(0, rnd.uniform(2, 10), (H, W, 1))
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    out = Image.fromarray(img)
    if rnd.random() < .5:  # uneven light
        v = np.asarray(out, np.float32)
        cx, cy, r = rnd.uniform(0, W), rnd.uniform(0, H), rnd.uniform(.6, 1.4) * max(W, H)
        yy, xx = np.mgrid[0:H, 0:W]
        g = 1 - rnd.uniform(.05, .3) * np.clip(np.hypot(xx - cx, yy - cy) / r, 0, 1)
        out = Image.fromarray(np.clip(v * g[..., None], 0, 255).astype(np.uint8))
    return out


def jitter(part, rnd):
    rgb, a = part.convert("RGB"), part.getchannel("A")
    rgb = ImageEnhance.Brightness(rgb).enhance(rnd.uniform(.6, 1.35))
    rgb = ImageEnhance.Contrast(rgb).enhance(rnd.uniform(.8, 1.3))
    look = rnd.random()
    if look < .2:     # brass / bronze
        rgb = ImageOps.colorize(ImageOps.grayscale(rgb), (40, 25, 5), (235, 190, 110))
    elif look < .35:  # black oxide
        rgb = ImageEnhance.Brightness(ImageOps.grayscale(rgb).convert("RGB")).enhance(rnd.uniform(.35, .6))
    elif look < .55:  # bright zinc
        rgb = ImageOps.grayscale(rgb).convert("RGB")
    rgb.putalpha(a)
    return rgb


def paste(canvas, occ, part, x, y, label_id, rnd):
    a = part.getchannel("A")
    if rnd.random() < .8:  # soft shadow
        sh = Image.new("RGBA", part.size, (0, 0, 0, 0))
        sh.putalpha(a.point(lambda v: int(v * rnd.uniform(.25, .5))).filter(ImageFilter.GaussianBlur(4)))
        canvas.alpha_composite(sh, (x + rnd.randint(2, 8), y + rnd.randint(2, 8)))
    canvas.alpha_composite(part, (x, y))
    m = np.asarray(a) > 100
    H, W = occ.shape
    ys, xs = np.nonzero(m)
    ys, xs = ys + y, xs + x
    keep = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
    occ[ys[keep], xs[keep]] = label_id


def make(cut, size, rnd):
    W, H = size
    canvas = background(size, rnd).convert("RGBA")
    occ = np.zeros((H, W), np.int32)
    layout = rnd.choices(["scatter", "catalog", "closeup"], [0.6, 0.2, 0.2])[0]
    items = []  # (part, x, y, is_screw)
    if layout == "scatter":
        n = rnd.randint(2, 18); target = rnd.uniform(.08, .35) * max(W, H)
        for _ in range(n):
            screw = rnd.random() < .6
            part = rnd.choice(cut["screw" if screw else "neg"])
            s = target * rnd.uniform(.6, 1.4) / max(part.size)
            if not screw:
                s *= rnd.uniform(.35, .7)
            s = min(s, 2.0)  # never blow a small cut-out up into a blurry blob
            part = part.resize((max(4, int(part.width * s)), max(4, int(part.height * s))), Image.LANCZOS)
            part = jitter(part.rotate(rnd.uniform(0, 360), expand=True, resample=Image.BICUBIC), rnd)
            items.append((part, rnd.randint(-part.width // 4, W - 3 * part.width // 4), rnd.randint(-part.height // 4, H - 3 * part.height // 4), screw))
    elif layout == "catalog":
        rows, cols = rnd.randint(1, 3), rnd.randint(3, 9)
        cell_w, cell_h = W / cols, H / rows
        canvas = Image.new("RGBA", size, (rnd.randint(235, 255),) * 3 + (255,))
        occ[:] = 0
        for r in range(rows):
            for c in range(cols):
                screw = rnd.random() < .8
                part = rnd.choice(cut["screw" if screw else "neg"])
                if part.width > part.height:      # stand it up like a product shot
                    part = part.rotate(90, expand=True)
                s = min(cell_w * .8 / part.width, cell_h * .75 / part.height, 2.5)
                part = part.resize((max(4, int(part.width * s)), max(4, int(part.height * s))), Image.LANCZOS)
                part = jitter(part.rotate(rnd.uniform(-12, 12), expand=True, resample=Image.BICUBIC), rnd)
                x = int(c * cell_w + (cell_w - part.width) / 2); y = int(r * cell_h + (cell_h - part.height) * rnd.uniform(.2, .6))
                items.append((part, x, y, screw))
    else:  # close-up
        for _ in range(rnd.randint(1, 3)):
            screw = rnd.random() < .75
            pool = [c for c in cut["screw" if screw else "neg"] if max(c.size) >= 110] or cut["screw" if screw else "neg"]
            part = rnd.choice(pool)
            s = min(rnd.uniform(.3, .8) * max(W, H) / max(part.size), 2.5)
            part = part.resize((max(4, int(part.width * s)), max(4, int(part.height * s))), Image.LANCZOS)
            part = jitter(part.rotate(rnd.uniform(0, 360), expand=True, resample=Image.BICUBIC), rnd)
            items.append((part, rnd.randint(-part.width // 6, max(1, W - 5 * part.width // 6)), rnd.randint(-part.height // 6, max(1, H - 5 * part.height // 6)), screw))
    areas = {}
    for i, (part, x, y, screw) in enumerate(items, start=1):
        paste(canvas, occ, part, x, y, i, rnd)
        areas[i] = int((np.asarray(part.getchannel("A")) > 100).sum())
    img = canvas.convert("RGB")
    if rnd.random() < .5:
        img = img.filter(ImageFilter.GaussianBlur(rnd.uniform(.3, 1.2)))
    labels = []
    for i, (part, x, y, screw) in enumerate(items, start=1):
        if not screw:
            continue
        ys, xs = np.nonzero(occ == i)
        if len(xs) == 0 or len(xs) < .45 * max(1, areas[i]):
            continue
        x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        if (x2 - x1) < 6 or (y2 - y1) < 6:
            continue
        labels.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    return img, labels


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    cut = load_cutouts()
    print({k: len(v) for k, v in cut.items()})
    out = Path(a.out); (out / "images").mkdir(parents=True, exist_ok=True); (out / "labels").mkdir(parents=True, exist_ok=True)
    nbox = 0
    for k in range(a.n):
        size = rnd.choice([(640, 640), (800, 600), (600, 800), (960, 640)])
        img, labels = make(cut, size, rnd)
        img.save(out / "images" / f"s_{k:05d}.jpg", quality=rnd.randint(70, 95))
        (out / "labels" / f"s_{k:05d}.txt").write_text("\n".join(labels) + ("\n" if labels else ""))
        nbox += len(labels)
    print(f"{a.n} images, {nbox} screw boxes")
