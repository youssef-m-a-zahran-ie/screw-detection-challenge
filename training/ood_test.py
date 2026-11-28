"""Run the shipped ONNX pipeline on docs/real_world_test/images and save annotated copies."""
import glob, json, os, sys
from pathlib import Path
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from detector import ScrewDetector
det = ScrewDetector("models/screw_yolo11n.onnx")
out = "docs/real_world_test/predictions"; os.makedirs(out, exist_ok=True)
res = {}
for p in sorted(glob.glob("docs/real_world_test/images/*.jpg")):
    im = Image.open(p).convert("RGB"); d, t = det.detect(im, conf=0.35)
    dr = ImageDraw.Draw(im); lw = max(2, max(im.size) // 300)
    for x in d:
        b = x["box"]; dr.rectangle(b, outline=(0, 0, 0), width=lw * 2); dr.rectangle(b, outline=(255, 230, 0), width=lw)
        dr.rectangle([b[0], b[1] - 14, b[0] + 70, b[1]], fill=(0, 0, 0)); dr.text((b[0] + 3, b[1] - 13), f"screw {x['score']:.2f}", fill=(255, 230, 0))
    im.save(f"{out}/{Path(p).name}", quality=85)
    res[Path(p).name] = {"detections": len(d), "scores": [x["score"] for x in d]}
    print(Path(p).name, len(d), [x["score"] for x in d])
json.dump(res, open(f"{out}/summary.json", "w"), indent=1)
