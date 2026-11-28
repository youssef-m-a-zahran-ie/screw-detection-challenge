# Screw Detection Challenge

A small screw detector (one class, `screw`) packaged as an offline web app.
It is a YOLO11n fine-tuned on public screw data, exported to ONNX and served by FastAPI and ONNX Runtime on CPU.
It runs within 2 CPUs and 1 GB RAM, with no network.

The design choices and the results are in [WRITEUP.md](WRITEUP.md).

## Build and run (same commands as the brief)

```bash
docker build --platform linux/arm64 -t submission .

docker run --rm -p 8000:8000 \
  --cpus=2 --memory=1g --memory-swap=1g --network=none \
  submission
```

The app is ready about 2 seconds after start.

**Important:** with `--network=none`, Docker gives the container no network interface, so `-p 8000:8000` cannot publish the port and http://localhost:8000 is not reachable from the browser.
To use the page, run the same command without that one flag:

```bash
docker run --rm -p 8000:8000 --cpus=2 --memory=1g --memory-swap=1g submission
```

Then open http://localhost:8000.

### Offline check (keeps `--network=none`)

The app needs no network: the weights are inside the image and nothing is downloaded at startup. To confirm it while the brief's exact command is running, query it from inside the container:

```bash
docker exec $(docker ps -q --filter ancestor=submission) \
  python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/health').read().decode())"
```

It prints the model name, its size and the input size.

1. Pick one or several images (JPEG or PNG, up to 12 MP) and press **Detect screws**.
2. Each image shows a box around every detected screw with its confidence (`screw 0.91`), the screw count and the inference time in ms.
3. With several images, the page shows the average inference time, with the first image left out as warm-up.
4. Click any result to see it at full resolution. Press Esc or click again to close it.

The confidence threshold can be changed on the page. The default is 0.35.

**What "inference time" means here:** it covers everything after the upload has arrived: JPEG/PNG decode, resize, the model, and NMS.
The page also shows the time of each step.

## Results in one line

Validation mAP@0.5 0.96 (precision 0.94, recall 0.95), about 115 ms per 12 MP JPEG on 2 CPU cores, 10.7 MB model, about 220 MB peak memory. Details and limits in [WRITEUP.md](WRITEUP.md).

## Repository layout

| Path | What it is |
| --- | --- |
| `Dockerfile` | `python:3.11-slim` (multi-arch) + ONNX Runtime. Weights are copied into the image |
| `app/main.py` | FastAPI server: `GET /` page, `POST /api/detect`, `GET /health` |
| `app/detector.py` | Pre-processing, ONNX Runtime session, NMS (NumPy only, no PyTorch at inference) |
| `app/static/index.html` | The page: upload, boxes drawn on canvas, count, timings, click to enlarge |
| `models/screw_yolo11n.onnx` | **The exact model file the app loads** (FP32, 640×640 input) |
| `models/labeler_d1.pt` | Helper model used only to fix source-B labels (see WRITEUP) |
| `training/get_data.sh` | Downloads both source datasets at pinned commits and builds `data/screws` |
| `training/prepare_data.py` | Merges the sources into one class, resizes, makes the leakage-safe split |
| `training/fix_head_boxes.py` | Model-assisted fix of head-only boxes in source B |
| `training/flag_incomplete.py` | Moves source-B images that still have unlabelled screws out of the set |
| `training/train.py` | Fine-tuning script (Ultralytics) |
| `training/export.py` | Export to ONNX |
| `training/evaluate.py` | Precision, recall, mAP@0.5 on the validation split, using the ONNX file |
| `training/failure_cases.py` | Saves the validation images with the most errors to `docs/failures/` |
| `training/ood_test.py` | Runs the shipped model on the 5 unseen Wikimedia photos in `docs/real_world_test/` |
| `benchmark.py` | Average latency and peak memory over a folder of images |
| `docs/` | Metrics, training curves, failure-case images, an out-of-distribution test on 5 Wikimedia photos |

## Retrain from scratch

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r training/requirements.txt

bash training/get_data.sh                                   # -> data/screws (1068 images) + data/d1only
python training/train.py --data data/d1only/data.yaml --epochs 12 --name labeler_d1   # helper model (or reuse models/labeler_d1.pt)
python training/fix_head_boxes.py --labeler models/labeler_d1.pt   # widen head-only boxes in source B
python training/flag_incomplete.py                          # move source-B images with unlabelled screws out
python training/train.py --epochs 14 --imgsz 640 --batch 8 --name screw_y11n          # CPU ok, GPU faster (--device 0)
python training/export.py --weights runs/detect/runs/screw_y11n/weights/best.pt
python training/evaluate.py
python training/failure_cases.py
python benchmark.py --images data/screws/images/val
```

`get_data.sh` also builds `data/d1only` (source A only) for the labeler.

How the shipped model was actually trained: 2 epochs from COCO-pretrained `yolo11n.pt`, then the run was interrupted and continued for 12 more epochs from that checkpoint (`--weights last.pt --epochs 12`, close-mosaic for the last 3), on 2 CPU cores. A single 14-epoch run reproduces it closely.

## Data and licences

| Source | What | Licence |
| --- | --- | --- |
| A. "Counting Screws" v8, Roboflow Universe, by capjamesg ([page](https://universe.roboflow.com/capjamesg/counting-screws)). Mirror used: [30002672/YOLO-V11-screw-detection @70dc239](https://github.com/30002672/YOLO-V11-screw-detection) | 387 top-down photos of machine screws in a tray, whole-screw boxes | CC BY 4.0 |
| B. [Abhishek8857/ScrewDetect @d3bcdd3](https://github.com/Abhishek8857/ScrewDetect), `data/processed/all` | 431 photos of socket-cap (Allen) machine screws M4 to M16 on desks, with washers, nuts, eye bolts, glasses, keyboards. Its two classes (new / rusted) are merged into `screw` | MIT |
| C. "bolts-washers" v3, Roboflow Universe ([page](https://universe.roboflow.com/screwdetector-zc07z/bolts-washers/dataset/3)). Mirror used: [3bsalam-1/Screw-Detector @9c604e2](https://github.com/3bsalam-1/Screw-Detector), `data/raw` | 250 photos (1920×1080) of bolts and machine screws on tables, with washers, bottles and boxes. Only the `Bolt` class is kept; washers and bottles stay as unlabelled look-alikes | MIT |

No photos were scraped from the web. The dataset is not committed to the repo, to keep it small; `training/get_data.sh` rebuilds it exactly from the pinned commits.

## Model and code licences

* **YOLO11n pretrained weights and the Ultralytics training code: AGPL-3.0** ([Ultralytics](https://github.com/ultralytics/ultralytics)). The fine-tuned weights are a derivative of them.
* The inference app uses only ONNX Runtime (MIT), FastAPI (MIT), Uvicorn (BSD), NumPy (BSD), Pillow (MIT-CMU).

## Tools used

The whole project was built with an AI assistant (Claude, by Anthropic).
It found the public datasets, wrote the data, training, export and app code, ran the training on a 2-CPU Linux machine, and drafted these documents.
All numbers in WRITEUP.md come from scripts in this repo.
