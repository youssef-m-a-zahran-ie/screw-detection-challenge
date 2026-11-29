# Write-up: Screw Detection Challenge

## Summary

| | Result | Limit |
| --- | --- | --- |
| Model | YOLO11n, fine-tuned, ONNX FP32, 640×640 input | |
| Model file | **10.7 MB** | ≤ 25 MB |
| Inference time, 12 MP JPEG | **≈115 ms** average (decode + resize + model + NMS), 2 x86 cores | ≤ 500 ms |
| Inference time, 12 MP PNG | **≈350–390 ms** (PNG decoding is most of it) | ≤ 500 ms |
| Peak memory of the server | **≈220 MB** (≈300 MB for 12 MP PNG) | 1 GB |
| Startup to ready | **≈1.6 s** | ≤ 30 s |
| Validation (539 held-out images, 3,655 screws, many nuts and washers) | precision 0.95, recall 0.93, **mAP@0.5 0.96** | |
| `linux/arm64` build | Built with `docker build --platform linux/arm64` and run with the brief's exact `docker run` limits | |

**Version 2 (this version).** The first submission (v1) was tested on a photo of machine screws mixed with hex nuts on a black surface. It found **none** of the ~10 screws and boxed a nut. The reason was the data, not the code: none of the v1 training sources had many nuts or washers labelled as "not a screw". v2 adds three datasets full of nuts and washers (left unlabelled, so they act as negatives) and lying screws on plain backgrounds, and trains longer on a GPU. On that same photo v2 finds 10 of ~10 screws and boxes no nut. On the new, harder validation set v1 scores mAP@0.5 0.51 and v2 0.96 (section 4).

## 1. Model choice

**Picked: YOLO11n (Ultralytics), COCO-pretrained, fine-tuned for one class.**

* 2.6 M parameters, 10.7 MB in FP32. The model step takes about 60 ms on 2 CPU cores at 640×640, which leaves most of the 500 ms budget for decoding a 12 MP photo.
* Anchor-free, with strong built-in augmentation (mosaic, scale, flips, HSV). That matters with a few thousand images.
* It exports cleanly to ONNX, so the app needs only ONNX Runtime, NumPy and Pillow. PyTorch is not in the image, which keeps it small and fast to start.

**Rejected:**

* **YOLO11s / YOLOv8s:** about 3× the compute and 2× the file. It would still fit for JPEG, but not with margin for 12 MP PNG (already ~390 ms) or a slower machine.
* **SSD-MobileNet / NanoDet:** faster, but weaker on small objects, and the training tooling would have cost time.
* **RT-DETR:** too heavy for 2 CPUs.

## 2. Data

I could not take my own photos in time. All data comes from six public datasets whose licences allow this use (links in the README; the exact merged set is on the `dataset` branch):

| Source | Images (train / val) | Screws labelled | What it adds |
| --- | --- | --- | --- |
| A. Counting Screws (CC BY 4.0) | 270 / 117 | 3,519 | Many machine screws in a tray, top-down |
| B. ScrewDetect (MIT), cleaned | 134 / 29 | 649 | Socket-cap screws M4 to M16 on desks, with washers, nuts, eye bolts |
| C. bolts-washers (MIT) | 225 / 25 | 2,815 | 1920×1080 photos of screws and bolts on tables, with washers and bottles |
| D. screw-nut-bolt (CC BY 4.0) **new** | 1,100 / 200 | 12,893 | Bolts and screws lying on a white surface, and piles of hex nuts and washers |
| E. Screw - Nut - Washer (CC BY 4.0) **new**, random 1,050-image subset | 898 / 150 | 2,219 | Close-ups of single screws, nuts and washers on many backgrounds |
| F. Screws and nuts (CC BY 4.0) **new** | 123 / 18 | 1,550 | Socket-cap screws lying next to hex nuts in a dark tray |

**What I did to the labels (no boxes drawn by hand):**

1. **One class.** Every screw or bolt became `screw`. Nuts, washers, bottles and other parts were removed from the labels, so they stay in the images as unlabelled look-alikes. D and F alone contain thousands of nuts and washers.
2. **Polygons to boxes.** C, D and E store polygons; each became its enclosing box. Broken polygons (larger than 60–90 % of the image) were dropped.
3. **Head-only boxes in B.** Screws lying on their side in B were often boxed only at the head. A helper model trained on A (`models/labeler_d1.pt`) widened those head boxes to the whole screw where it clearly could; 193 of 1,858 boxes changed (`training/fix_head_boxes.py`, sample in `docs/relabel_samples.jpg`).
4. **Unlabelled screws in B.** B images where the helper saw a confident screw with no label were left out (268 of 431), because a missing label teaches the model to ignore real screws (`training/flag_incomplete.py`).

The helper model's output was checked by the AI assistant on sample sheets, not by a person, so this is reported as label repair, not as the auto-labelling bonus.

**Leakage-safe split.** Sources with their own valid/test split keep it. Sources without one (B, D) are sorted by file name (capture order) and split in blocks of 20 consecutive frames, so near-identical frames never land on both sides.

**Not in the data:** nails, paper clips, pens, keys and coins as negatives, and phone photos from 30–100 cm of a real desk. That is the next gap (section 6).

## 3. Fitting the budget

| Step | What I did | Cost / gain (measured on 2 x86 cores) |
| --- | --- | --- |
| Model size | nano instead of small | Model step ≈60 ms; about 3× less compute than "s" |
| Input size | 640×640 letterbox | 416–512 would be ~2× faster but loses small screws photographed from 100 cm; 640 fits, so it stays |
| Runtime | ONNX Runtime CPU, 2 intra-op threads, full graph optimisation, NMS in NumPy | No PyTorch in the image; startup ≈1.6 s; peak RSS ≈220 MB |
| JPEG decode | Pillow `draft()` decodes a 12 MP JPEG directly at 1/2–1/8 scale | ≈30–45 ms instead of ≈250 ms for a full decode plus resize |
| PNG decode | PNG has no draft mode; integer `reduce()` before the final resize | 12 MP PNG still ≈250–300 ms to decode: the slow path, but under 500 ms in total |
| Warm-up | One dummy inference at startup | The first user image is not penalised |
| Concurrency | One worker, one image at a time behind a lock | Timings stay honest on 2 cores and memory stays flat |
| Training | v1 on 2 CPU cores (14 epochs); v2 on a free Colab T4 GPU (60 epochs, 35 min) | Training hardware does not change the shipped file: same architecture, same size, same speed |
| Quantisation | Not done. FP32 already fits with 4× margin for JPEG | |

**What the page reports as inference time:** for each image, the time from "upload received" to "detections ready" (decode + resize + model + NMS). Upload and drawing are not counted. With several images the page shows the average with the first left out.

## 4. Results

**Validation set** (the ONNX file as shipped, IoU 0.5, `training/evaluate.py`). Same 539 images for both versions:

| Subset | Images | v2 precision | v2 recall | **v2 mAP@0.5** | v1 mAP@0.5 |
| --- | --- | --- | --- | --- | --- |
| All | 539 | 0.950 | 0.930 | **0.961** | 0.512 |
| A. Counting Screws | 117 | 0.951 | 0.985 | 0.981 | 0.980 |
| B. ScrewDetect | 29 | 0.979 | 0.972 | 0.977 | 0.971 |
| C. bolts-washers (tables) | 25 | 0.935 | 0.827 | 0.881 | 0.853 |
| D. screw-nut-bolt (nuts and bolts) | 200 | 0.957 | 0.902 | 0.953 | 0.219 |
| E. screw-nut-washer (close-ups) | 150 | 0.949 | 0.918 | 0.964 | 0.015 |
| F. screws and nuts (dark tray) | 18 | 0.964 | 0.946 | 0.950 | 0.101 |

v2 keeps v1's accuracy on the old sources and fixes the new ones, where v1 mistook nuts and washers for screws. At the app's default threshold (conf 0.35): 3,423 correct, 215 false positives, 232 missed → precision 0.94, recall 0.94 (`docs/failures/summary.json`). mAP@0.5:0.95 is 0.73: boxes are found reliably, but their edges are less exact, mostly on long screws at an angle.

Training curves: `docs/results.csv`. Precision-recall curve: `docs/PR_curve.png`.

**Speed and memory** (`benchmark.py` and the running server; 2-core x86-64 Linux, same pinned packages as the image):

| Input | Mean time per image (first excluded) | Peak RSS |
| --- | --- | --- |
| 12 MP JPEG (4000×3000), through the HTTP server | ≈115 ms (decode ≈35, resize ≈19, model ≈60, NMS ≈1) | ≈220 MB |
| 12 MP PNG | ≈350–390 ms (max seen 434 ms) | ≈300 MB |
| Validation images (≤ 1280 px) | ≈72 ms | ≈170 MB |

The Docker image was built for `linux/arm64` and run with the brief's exact `docker run` line on an x86 Windows PC (Docker Desktop, emulated with QEMU). It started, served the page and returned detections. Times under emulation are about 50× slower and say nothing about real ARM speed; on an Apple M2 they should be at or below the x86 numbers above.

Note on the run command: with `--network=none` Docker gives the container no network interface, so `-p 8000:8000` cannot publish the port and the browser cannot reach the page. To use the page, run the same command without `--network=none`. To check offline operation, keep `--network=none` and query the app from inside the container (README, "Offline check").

**Photo of screws mixed with nuts on black** (a product photo, not committed to the repo because of its copyright):

| | Screws found (of ~10) | Boxes on nuts |
| --- | --- | --- |
| v1 | 0 | 1 |
| v2 | 10 (plus one small extra box on a partly hidden head) | 0 |

**Out-of-distribution check on 5 unseen Wikimedia photos** (`docs/real_world_test/`, conf 0.35, annotated outputs in `predictions/`):

| Photo | Machine screws | v1 | v2 |
| --- | --- | --- | --- |
| 7 long slotted screws and a coin | 7 | 0 found | 4 boxes covering 6 screws (two boxes each cover a touching pair); coin ignored |
| 3 hex bolts and 2 pan-head screws on wood, with 2 washers and a threaded rod | 5 | 0 found | 3 found (both pan-heads, one hex bolt); washers and rod ignored |
| One socket-cap M6, close-up | 1 | 1 | 1, but the box covers only the thread |
| Hex bolt with nut, and a pointed wood screw | 1 | 1 box, on the nut | 1 box, on the bolt's head (not the whole bolt); nut ignored |
| Wood screws, a nail and furniture fittings | ~2 | 3 false positives | 2 plastic caps and the nail still boxed |

Out of distribution v2 is clearly better than v1, but still far from its validation score: very large close-ups get partial boxes, touching screws merge, and round plastic caps and a nail still fire.

## 5. Failure cases

`docs/failures/` holds the validation images with the most errors (green = label, yellow = correct, red = false positive, magenta = missed). The patterns:

1. **Dense piles.** In D's heaps of bolts and in A's tray, touching screws produce extra or merged boxes.
2. **Very small screws in wide shots.** C's photos show a whole table from ~1.5–2 m; short screws are 10–15 px after resizing to 640 and are often missed (C recall 0.83).
3. **Round objects that are not nuts.** Plastic caps and coin-like shapes can still be boxed; nuts and washers are now mostly ignored because thousands of them were in training.
4. **Large close-ups.** When one screw fills the frame, the box often covers only the thread or the head.
5. **Label noise.** Some remaining "errors" are imperfect labels (head-only or missing boxes), not model mistakes.

### Tried and rejected: synthetic copy-paste images (v3)

After v2 I tried to close the out-of-distribution gap without new photos. Screws were cut out of the training images and pasted onto new backgrounds, following the copy-paste augmentation idea of Ghiasi et al. 2021 (`make_synthetic.py` and the `s_*` images on the `dataset` branch). The model was then fine-tuned from v2 on real plus synthetic images.

| | v2 (kept) | v3, epoch 1 |
| --- | --- | --- |
| Validation mAP@0.5 (same 539 real images) | **0.961** | 0.945 |
| Validation mAP@0.5:0.95 | **0.727** | 0.617 |

v3 was worse on every validation source. On a catalog-style test image it was also unstable: 19, then 13, then 0 boxes after epochs 1, 2 and 3. The pasted screws have sharp cut edges and lighting that does not match the background, so the model partly learns to find paste artefacts instead of screws. I discarded v3, and the app ships v2. The lesson matches next step 1: the missing piece is real in-domain photos, not more synthetic variety.

## 6. Next steps

**With more time:**

1. **Take my own photos.** 150+ phone photos of desks at 30–100 cm with nails, nuts, washers, coins, paper clips, pens and keys, labelled by hand. Nails, paper clips, pens and keys are still missing from the training data.
2. **Hard-negative mining:** run the model on screw-free desk photos and add every false positive as background.
3. **Tiling (SAHI-style) for wide 12 MP shots.** With ~115 ms per JPEG, two tiles plus the full view fit the budget.
4. **INT8 static quantisation** with calibration images, then measure speed and mAP before and after.

**For a live video feed on real edge hardware:**

* Run on the device's NPU or GPU (TensorRT, RKNN, Hailo, Core ML) in INT8.
* Use a 416–512 input and detect on every Nth frame, with a light tracker (ByteTrack) in between so each screw keeps its ID and the count does not flicker.
* Decode frames in hardware and avoid copies; budget per frame, not per image.
* Smooth the count over a short window and report it only once it is stable.

## Tools used

Built with Claude (Anthropic) as an AI assistant. It found and downloaded the datasets, wrote all code, ran the v1 training on a 2-CPU cloud machine and the v2 training on a free Google Colab GPU, checked label samples, and drafted this write-up. Every number above comes from a script in this repository.
