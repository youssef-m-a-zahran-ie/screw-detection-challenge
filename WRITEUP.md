# Write-up: Screw Detection Challenge

## Summary

| | Result | Limit |
| --- | --- | --- |
| Model | YOLO11n, fine-tuned, ONNX FP32, 640×640 input | |
| Model file | **10.7 MB** | ≤ 25 MB |
| Inference time, 12 MP JPEG | **≈115 ms** average (decode + resize + model + NMS), 2 x86 cores | ≤ 500 ms |
| Inference time, 12 MP PNG | **≈345 ms** (PNG decoding alone is most of it) | ≤ 500 ms |
| Peak memory of the server | **≈220 MB** | 1 GB |
| Startup to ready | **≈1.6 s** | ≤ 30 s |
| Validation (171 held-out images, 1,469 screws) | precision 0.94, recall 0.95, **mAP@0.5 0.96** | |
| `linux/arm64` build | Built with `docker build --platform linux/arm64` and run with the brief's exact `docker run` limits | |

The validation numbers are high, but they come from the same three public sources as the training data.
On 5 unseen Wikimedia photos (product shots, close-ups) the model does much worse (section 4).
That gap is the honest headline: **the main risk on the hidden set is generalisation, not speed or memory.**

## 1. Model choice

**Picked: YOLO11n (Ultralytics), COCO-pretrained, fine-tuned for one class.**

* 2.6 M parameters, 10.7 MB in FP32. The model step takes about 60 ms on 2 CPU cores at 640×640, which leaves most of the 500 ms budget for decoding a 12 MP photo.
* Anchor-free, and the training pipeline has strong augmentation built in (mosaic, scale, flips, HSV). That matters with a few hundred images.
* It exports cleanly to ONNX, so the app needs only ONNX Runtime, NumPy and Pillow. PyTorch is not in the image, which keeps it small and fast to start.

**Rejected:**

* **YOLO11s / YOLOv8s:** about 3× the compute and 2× the file. It would still fit 500 ms for JPEG, but not with margin for PNG, tiling or a slower reviewer machine. I chose margin.
* **SSD-MobileNet / NanoDet:** faster, but weaker on small objects, and the training tooling would have cost time I did not have.
* **RT-DETR:** too heavy for 2 CPUs.

## 2. Data

I could not take my own photos in time. All data comes from three public datasets whose licences allow this use (links and pinned commits in the README):

| Source | Images (train / val) | Screws labelled | What it adds |
| --- | --- | --- | --- |
| A. Counting Screws (CC BY 4.0) | 270 / 117 | 3,519 | Many machine screws in a tray, top-down, whole-screw boxes |
| B. ScrewDetect (MIT) | 134 / 29 (of 431) | 649 | Socket-cap screws M4 to M16 on desks, next to washers, nuts, eye bolts, glasses |
| C. bolts-washers (MIT) | 225 / 25 | 2,815 | 1920×1080 photos of screws and bolts on tables, with washers and bottles: closest to the brief |

**Cleaning and labelling (about 1.5 hours).** I did not draw boxes by hand. The work went into checking and repairing labels:

1. **Class merge.** B has two classes (new / rusted screw) and C has Bolt / Bottle / Washer. Every screw or bolt became `screw`. Washers and bottles were removed from the labels, so they stay in the images as unlabelled look-alikes the model must learn to ignore.
2. **Polygons to boxes.** C stores polygons; each became its enclosing box. Boxes larger than 60 % of the image (broken polygons in rotated copies) were dropped.
3. **Head-only boxes in B.** Many screws lying on their side in B are boxed only at the head, while A, C and the brief box the whole screw. I trained a helper model on A only (`models/labeler_d1.pt`, mAP@0.5 0.97 on A's validation). Where a B head box lies inside a helper prediction that is at least 1.5× larger, the head box was widened to that prediction. 193 of 1,858 boxes were widened and 6 duplicates removed (`training/fix_head_boxes.py`; before/after sample in `docs/relabel_samples.jpg`). Some widenings are wrong (two touching screws merged into one box), so this step is a partial fix, not a clean relabel.
4. **Unlabelled screws in B.** Some B images show screws with no box. Training on them teaches the model to ignore real screws. The helper model flagged every B image where it saw a confident screw (≥ 0.5) that no label covered; those 268 images were left out (`training/flag_incomplete.py`, list in `docs/dropped_incomplete.json`). This is deliberately aggressive: the helper also fires on hose clamps and eye bolts, so some good images were lost. A missing label does more harm than a missing image.

The helper model's output was checked by the AI assistant on sample sheets, **not by a person**, so this does not count as the auto-labelling bonus. It is reported as a label-repair step.

**Split without leakage.** A and C keep the split they were published with (valid + test become validation; C's Roboflow augmentations exist only in its training split). B is split by blocks of 20 consecutive frames, so near-identical neighbouring frames never land on both sides.

## 3. Fitting the budget

| Step | What I did | Cost / gain (measured on 2 x86 cores) |
| --- | --- | --- |
| Model size | nano instead of small | Model step ≈60 ms; about 3× less compute than "s" |
| Input size | 640×640 letterbox | 416–512 would be ~2× faster but loses screws photographed from 100 cm; 640 fits, so it stays |
| Runtime | ONNX Runtime CPU, 2 intra-op threads, full graph optimisation, NMS in NumPy | No PyTorch in the image; startup ≈1.6 s; peak RSS ≈220 MB |
| JPEG decode | Pillow `draft()` decodes a 12 MP JPEG directly at 1/2–1/8 scale | 12 MP JPEG decode ≈30–45 ms instead of ≈250 ms for a full decode plus resize |
| PNG decode | PNG has no draft mode; integer `reduce()` before the final resize | 12 MP PNG still ≈250 ms to decode: PNG is the slow path, but stays under 500 ms in total |
| Warm-up | One dummy inference at startup | The first user image is not penalised |
| Concurrency | One worker, one image at a time behind a lock | Timings stay honest on 2 cores and memory stays flat |
| Quantisation | Not done (out of time). FP32 already fits with 4× margin for JPEG | |

**What the page reports as inference time:** for each image, the time from "upload received" to "detections ready" (decode + resize + model + NMS). Upload and drawing are not counted. The breakdown is shown under each image. With several images the page shows the average with the first left out.

## 4. Results

**Validation set** (the ONNX file as shipped, IoU 0.5, `training/evaluate.py`):

| Subset | Images | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | --- | --- | --- | --- | --- |
| All | 171 | 0.942 | 0.947 | **0.960** | 0.663 |
| A. Counting Screws | 117 | 0.945 | 0.988 | 0.980 | 0.690 |
| B. ScrewDetect | 29 | 0.963 | 0.961 | 0.971 | 0.742 |
| C. bolts-washers (tables, closest to the brief) | 25 | 0.906 | 0.806 | 0.853 | 0.516 |

At the app's default threshold (conf 0.35): 1,407 correct, 102 false positives, 62 missed → precision 0.93, recall 0.96 (`docs/failures/summary.json`).
Training curves: `docs/results.png`. Precision-recall curve: `docs/PR_curve.png`.

**Speed and memory** (`benchmark.py` and the running server; 2-core x86-64 Linux, Python 3.13, ONNX Runtime 1.20.1, same pinned packages as the image):

| Input | Mean time per image (first excluded) | Peak RSS |
| --- | --- | --- |
| 12 MP JPEG (4000×3000), through the HTTP server | 115 ms (decode 35, resize 19, model 62, NMS 1) | 219 MB |
| 12 MP PNG | 344 ms | 297 MB |
| Validation images (≤ 1280 px) | 72 ms | 171 MB |

The Docker image was also built for `linux/arm64` and run with the brief's exact `docker run` line on an x86 Windows PC (Docker Desktop, emulated with QEMU). It started, served the page and returned correct detections. Times under emulation are about 50× slower and say nothing about real ARM speed. On an Apple M2 the times should be at or below the x86 numbers above.

Note on the run command: with `--network=none` Docker gives the container no network interface at all, so `-p 8000:8000` cannot publish the port and the browser cannot reach it. To use the page, run the same command without `--network=none`. To check that the app works offline, keep `--network=none` and query it from inside the container (README, "Offline check").

**Out-of-distribution check on 5 unseen Wikimedia photos** (`docs/real_world_test/`, conf 0.35, annotated outputs in `predictions/`):

| Photo | Machine screws | Detected | Notes |
| --- | --- | --- | --- |
| 7 long slotted screws and a coin on white paper | 7 | 0 | All missed. Best score 0.32. |
| 3 hex bolts and 2 pan-head screws on a wooden board, with washers and a threaded rod | 5 | 0 | All missed. |
| One socket-cap M6, close-up | 1 | 1 (0.64) | Correct. |
| Hex bolt with nut, and a pointed wood screw | 1 | 1 (0.37) | Box on the nut, not the bolt: 1 false positive, 1 miss. |
| Wood screws, a nail and furniture fittings | ~2 | 5 | 2 plausible hits on the small machine-screw-like parts; 3 false positives, 2 of them on round plastic caps. |

Out of distribution the model is far from its validation score: it misses long, thin screws lying flat on plain backgrounds and large close-ups, and fires on round "head-like" objects (caps, nuts). None of the three training sources has that kind of picture.

## 5. Failure cases

`docs/failures/` holds the validation images with the most errors (green = label, yellow = correct, red = false positive, magenta = missed). The patterns, here and in the out-of-distribution photos:

1. **Very small screws in wide shots.** C's photos show a whole table from ~1.5–2 m. After resizing 1920×1080 to 640, a short screw is 10–15 px and is often missed. This is the main reason C scores lowest.
2. **Piles of touching screws.** In A's tray photos, overlapping screws produce extra boxes over the pile (false positives) or merge two screws into one box.
3. **Round head-like objects.** Nuts, plastic caps and coin-like shapes get boxed. B taught "a round head seen from above is a screw", because upright socket-cap screws show only their head.
4. **Long thin screws on plain backgrounds and close-ups.** Not represented in training at all.
5. **Label noise.** Part of the remaining "errors" in B and C are imperfect labels, not model mistakes.

## 6. Next steps

**With more time:**

1. **Take my own photos.** 150+ phone photos of desks at 30–100 cm with nails, nuts, washers, coins and paper clips, labelled by hand. This is the biggest gap: no training source has nails, paper clips or long thin screws on paper.
2. **Hard-negative mining.** Run the model on screw-free desk photos and add every false positive (nuts, caps, coins) as background.
3. **Hand-check the 268 dropped B images** and put the correctly labelled ones back.
4. **Tiling (SAHI-style) for wide 12 MP shots.** With 115 ms per JPEG, two tiles plus the full view fit the budget; four tiles would need INT8.
5. **INT8 static quantisation** with calibration images, then measure speed and mAP before and after.

**For a live video feed on real edge hardware:**

* Run on the device's NPU or GPU (TensorRT, RKNN, Hailo, Core ML) in INT8 instead of the CPU.
* Use a 416–512 input and detect on every Nth frame, with a light tracker (ByteTrack) in between so each screw keeps its ID and the count does not flicker.
* Decode frames in hardware and avoid copies; budget per frame instead of per image.
* Smooth the count over a short window and only report it once it is stable.

## Tools used

The project was built with Claude (Anthropic) as an AI assistant. It found the datasets, wrote all code, ran the training on a 2-CPU cloud machine, checked label samples, and drafted this write-up. Every number above comes from a script in this repository.
