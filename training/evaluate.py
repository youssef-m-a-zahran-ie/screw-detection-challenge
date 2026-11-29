"""Precision / recall / mAP@0.5 on the validation split, using the exported ONNX model
(the exact file the app ships). Reported for the whole split and for each source,
because the sources differ a lot (tray close-ups, socket-cap heads, cluttered tables)."""
import argparse, glob, json, os
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/screw_yolo11n.onnx")
ap.add_argument("--root", default="data/screws")
ap.add_argument("--imgsz", type=int, default=640)
a = ap.parse_args()
root = os.path.abspath(a.root)
subsets = {"all": "", "A_counting_screws": "a_", "B_screwdetect": "b_", "C_bolts_washers": "c_",
           "D_screw_nut_bolt": "d_", "E_screw_nut_washer": "e_", "F_screws_and_nuts": "f_"}
res = {}
for name, pre in subsets.items():
    imgs = sorted(glob.glob(f"{root}/images/val/{pre}*.jpg"))
    lst = f"{root}/val_{name}.txt"
    open(lst, "w").write("\n".join(imgs) + "\n")
    yml = f"{root}/val_{name}.yaml"
    open(yml, "w").write(f"path: {root}\ntrain: {lst}\nval: {lst}\nnames:\n  0: screw\n")
    m = YOLO(a.model, task="detect").val(data=yml, imgsz=a.imgsz, batch=1, device="cpu", conf=0.001, iou=0.6,
                                         plots=(name == "all"), project="runs", name=f"val_{name}", exist_ok=True, verbose=False)
    res[name] = {"images": len(imgs), "precision": round(float(m.box.mp), 3), "recall": round(float(m.box.mr), 3),
                 "mAP50": round(float(m.box.map50), 3), "mAP50_95": round(float(m.box.map), 3)}
    print(name, res[name])
os.makedirs("docs", exist_ok=True)
json.dump(res, open("docs/val_metrics.json", "w"), indent=2)
