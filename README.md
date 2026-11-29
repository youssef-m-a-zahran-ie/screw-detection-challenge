# Screw Detection Challenge

A small screw detector (one class, `screw`) packaged as an offline web app.
It is a YOLO11n fine-tuned on public screw data, exported to ONNX and served by FastAPI and ONNX Runtime on CPU.
It runs within 2 CPUs and 1 GB RAM, with no network.

The design choices and the results are in [WRITEUP.md](WRITEUP.md).

![The app: drag and drop images, boxes with confidence, screw count and timings per image](docs/ui.png)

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

1. Drag and drop one or several images (JPEG or PNG, up to 12 MP) onto the page, click to browse, or paste with Ctrl+V. Detection starts right away; **Detect screws** runs it again, for example after changing the confidence slider.
2. Each image shows a box around every detected screw with its confidence (`screw 0.91`), the screw count and the inference time in ms.
3. With several images, the page shows the average inference time, with the first image left out as warm-up.
4. Click any result to open it full screen; switch between fit-to-screen and actual size, and use ← / → to move between images. Esc closes it.

The confidence threshold can be changed with the slider. The default is 0.35. The page is fully self-contained (no web fonts or CDNs), so it works with no network.

**What "inference time" means here:** it covers everything after the upload has arrived: JPEG/PNG decode, resize, the model, and NMS.
The page also shows the time of each step.

## Results in one line

Version 2: validation mAP@0.5 0.96 on 539 held-out images full of nuts and washers (precision 0.95, recall 0.93; v1 scored 0.51 on the same set), about 115 ms per 12 MP JPEG on 2 CPU cores, 10.7 MB model, about 220 MB peak memory. Details, the v1 → v2 story and the limits are in [WRITEUP.md](WRITEUP.md).

## Repository layout

| Path | What it is |
| --- | --- |
| `Dockerfile` | `python:3.11-slim` (multi-arch) + ONNX Runtime. Weights are copied into the image |
| `app/main.py` | FastAPI server: `GET /` page, `POST /api/detect`, `GET /health` |
| `app/detector.py` | Pre-processing, ONNX Runtime session, NMS (NumPy only, no PyTorch at inference) |
| `app/static/index.html` | The page: upload, boxes drawn on canvas, count, timings, click to enlarge |
| `models/screw_yolo11n.onnx` | **The exact model file the app loads** (FP32, 640×640 input) |
| `models/screw_v2_best.pt` | The same model before ONNX export (for retraining or re-export) |
| `models/labeler_d1.pt` | Helper model used only to fix source-B labels (see WRITEUP) |
| `training/get_data.sh` | Downloads both source datasets at pinned commits and builds `data/screws` |
| `training/prepare_data.py` | Merges the sources into one class, resizes, makes the leakage-safe split |
| `training/fix_head_boxes.py` | Model-assisted fix of head-only boxes in source B |
| `training/flag_incomplete.py` | Moves source-B images that still have unlabelled screws out of the set |
| `training/add_roboflow_source.py` | Adds a Roboflow YOLOv8 export (boxes or polygons), keeping only screw classes |
| `training/colab_train.sh` | The exact GPU training run used for v2 (Colab T4, 60 epochs) |
| `training/train.py` | Fine-tuning script (Ultralytics) |
| `training/export.py` | Export to ONNX |
| `training/evaluate.py` | Precision, recall, mAP@0.5 on the validation split, using the ONNX file |
| `training/failure_cases.py` | Saves the validation images with the most errors to `docs/failures/` |
| `training/ood_test.py` | Runs the shipped model on the 5 unseen Wikimedia photos in `docs/real_world_test/` |
| `benchmark.py` | Average latency and peak memory over a folder of images |
| `docs/` | Metrics, training curves, failure-case images, an out-of-distribution test on 5 Wikimedia photos |

## Retrain from scratch

**Fastest: the exact merged dataset is on the `dataset` branch.** On a Colab GPU runtime:

```bash
!git clone -q --depth 1 -b dataset https://github.com/youssef-m-a-zahran-ie/screw-detection-challenge d && bash d/colab_train.sh
```

That is the run that produced v2 (YOLO11n from COCO weights, 60 epochs, 640 px, batch 32, about 35 minutes on a T4). Then, on any machine:

```bash
pip install -r training/requirements.txt
python training/export.py --weights screw_v2_best.pt          # -> models/screw_yolo11n.onnx
python training/evaluate.py                                   # needs data/screws (the dataset branch's data/ folder)
python training/failure_cases.py
python training/ood_test.py
python benchmark.py --images data/screws/images/val
```

**Rebuilding the dataset from the original sources:**

```bash
bash training/get_data.sh                                     # sources A, B, C (GitHub, pinned commits) -> data/screws + data/d1only
python training/train.py --data data/d1only/data.yaml --epochs 12 --name labeler_d1   # or reuse models/labeler_d1.pt
python training/fix_head_boxes.py --labeler models/labeler_d1.pt
python training/flag_incomplete.py
# sources D, E, F: download from Roboflow Universe as YOLOv8 (free sign-in), then
python training/add_roboflow_source.py --src <screw-nut-bolt v1> --prefix d_ --keep 0,2
python training/add_roboflow_source.py --src <Screw - Nut - Washer v1, 900/150 subset> --prefix e_ --keep 1
python training/add_roboflow_source.py --src <Screws and nuts v1> --prefix f_ --keep 1
```

v1 (the first submission) was trained on sources A–C only, on 2 CPU cores (2 epochs from COCO, then 12 more from that checkpoint).

## Data and licences

| Source | What | Licence |
| --- | --- | --- |
| A. "Counting Screws" v8, Roboflow Universe, by capjamesg ([page](https://universe.roboflow.com/capjamesg/counting-screws)). Mirror used: [30002672/YOLO-V11-screw-detection @70dc239](https://github.com/30002672/YOLO-V11-screw-detection) | 387 top-down photos of machine screws in a tray, whole-screw boxes | CC BY 4.0 |
| B. [Abhishek8857/ScrewDetect @d3bcdd3](https://github.com/Abhishek8857/ScrewDetect), `data/processed/all` | 431 photos of socket-cap (Allen) machine screws M4 to M16 on desks, with washers, nuts, eye bolts, glasses, keyboards. Its two classes (new / rusted) are merged into `screw` | MIT |
| C. "bolts-washers" v3, Roboflow Universe ([page](https://universe.roboflow.com/screwdetector-zc07z/bolts-washers/dataset/3)). Mirror used: [3bsalam-1/Screw-Detector @9c604e2](https://github.com/3bsalam-1/Screw-Detector), `data/raw` | 250 photos (1920×1080) of bolts and machine screws on tables, with washers, bottles and boxes. Only the `Bolt` class is kept; washers and bottles stay as unlabelled look-alikes | MIT |
| D. "screw-nut-bolt" v1, Roboflow Universe ([page](https://universe.roboflow.com/logesh-s-workspace/screw-nut-bolt/dataset/1)) | 1,300 photos of bolts and screws lying on a white surface, and piles of hex nuts and washers. `bolt` and `screw` kept; nuts stay as unlabelled negatives | CC BY 4.0 |
| E. "Screw - Nut - Washer" v1, Roboflow Universe ([page](https://universe.roboflow.com/alexiss-workspace-fznnn/screw-nut-washer-zyrsr/dataset/1)) | Random 1,050 of 3,532 close-ups of screws, nuts and washers. `Screw` kept | CC BY 4.0 |
| F. "Screws and nuts" v1, Roboflow Universe ([page](https://universe.roboflow.com/zians-workspace/screws-and-nuts-k7why/dataset/1)) | 141 photos of socket-cap screws lying next to hex nuts in a dark tray. `Screws` kept | CC BY 4.0 |

No photos were scraped from the web. The merged dataset (images and labels, 3,291 images) is on the `dataset` branch of this repository, so `main` stays small.

## Model and code licences

* **YOLO11n pretrained weights and the Ultralytics training code: AGPL-3.0** ([Ultralytics](https://github.com/ultralytics/ultralytics)). The fine-tuned weights are a derivative of them.
* The inference app uses only ONNX Runtime (MIT), FastAPI (MIT), Uvicorn (BSD), NumPy (BSD), Pillow (MIT-CMU).

## Tools used

The whole project was built with an AI assistant (Claude, by Anthropic).
It found and downloaded the public datasets, wrote the data, training, export and app code, ran v1's training on a 2-CPU Linux machine and v2's on a free Google Colab GPU, and drafted these documents.
All numbers in WRITEUP.md come from scripts in this repo.
