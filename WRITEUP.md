# Write-up: Screw Detection Challenge

## Summary

| | Result | Limit |
| --- | --- | --- |
| Model | YOLO11n, fine-tuned, ONNX FP32, 640×640 input | |
| Model file | **{MODEL_MB} MB** | ≤ 25 MB |
| Inference time, 12 MP JPEG, 2 CPUs | **{LAT_JPEG} ms** average (decode + resize + model + NMS) | ≤ 500 ms |
| Peak memory of the server | **{PEAK_MB} MB** | 1 GB |
| Startup to ready | **{STARTUP} s** | ≤ 30 s |
| Validation (171 held-out images) | precision {P_ALL}, recall {R_ALL}, **mAP@0.5 {MAP_ALL}** | |

{HEADLINE}

## 1. Model choice

**Picked: YOLO11n (Ultralytics), COCO-pretrained, fine-tuned for one class.**

* At 2.6 M parameters it is about 10 MB in FP32 and runs in about 200 ms per image on 2 CPU cores at 640×640, which leaves room under the 500 ms budget for decoding a 12 MP photo.
* It is anchor-free and the training pipeline has strong augmentation built in (mosaic, scale, flips, HSV). That matters with a few hundred images.
* It exports cleanly to ONNX, so the app needs only ONNX Runtime and NumPy. PyTorch is not in the image, which keeps it small and starts fast.

**Rejected:**

* **YOLO11s / YOLOv8s:** about 3× the compute. Measured on this machine, the nano model's model step was ~180–220 ms; the small model would be close to or over 500 ms once decoding is added.
* **SSD-MobileNet / NanoDet:** faster, but weaker on small objects, and the training tooling would have cost time I did not have.
* **RT-DETR:** too heavy for 2 CPUs.

## 2. Data

I could not take my own photos in time, so the data comes from three public datasets with licences that allow this use (details and links in the README):

| Source | Images used (train / val) | Screws labelled | What it adds |
| --- | --- | --- | --- |
| A. Counting Screws (CC BY 4.0) | 270 / 117 | {BOX_A} | Many machine screws, whole-screw boxes, top-down, plastic tray |
| B. ScrewDetect (MIT) | 134 / 29 (of 431) | {BOX_B} | Socket-cap screws M4–M16 on desks, next to washers, nuts, eye bolts, glasses |
| C. bolts-washers (MIT) | 225 / 25 | {BOX_C} | Phone-style 1920×1080 photos of screws and bolts on tables, with washers and bottles: the closest to the brief |

**Labelling and cleaning (about 1.5 hours):** I did not draw boxes by hand. The work went into checking and repairing the labels:

1. **Class merge.** B has two classes (new / rusted screw) and C has Bolt / Bottle / Washer. Everything that is a screw or bolt became `screw`. Washers and bottles were dropped from the labels, so they stay in the images as unlabelled look-alikes the model must learn to ignore.
2. **Polygons to boxes.** C stores polygons; each became the box around it. Boxes larger than 60 % of the image (broken polygons in rotated copies) were dropped.
3. **Head-only boxes in B.** Looking at B, many screws lying on their side are boxed only at the head, while A, C and the brief box the whole screw. I trained a helper model on A only (`models/labeler_d1.pt`, mAP@0.5 0.97 on A's validation) and used it to widen a B head box to the predicted whole-screw box when the head box lies inside it and the prediction is at least 1.5× larger. 193 of 1,858 boxes were widened; 6 resulting duplicates were removed (`training/fix_head_boxes.py`, before/after in `docs/relabel_samples.jpg`).
4. **Unlabelled screws in B.** Some B images have clearly visible screws with no box at all. Training on them teaches the model to ignore real screws. The helper model flagged every B image where it saw a confident screw (≥ 0.5) that no label covered; those 268 images were left out (`training/flag_incomplete.py`, list in `docs/dropped_incomplete.json`). This is deliberately aggressive: the helper also fires on hose clamps and eye bolts, so some good images were lost too. I accepted that, because a missing label does more harm than a missing image.

The helper model's output was **checked by me (the AI assistant) on sample sheets, not by a person**, so this does not count as the "auto-labelling" bonus. It is a label repair step, and it is reported as such.

**Split without leakage.** A and C keep the split they were published with (A's valid+test and C's valid+test become validation; C's Roboflow augmentations are only in its training split). B is split by blocks of 20 consecutive frames, so near-identical neighbouring frames never land on both sides.

**Limit of this validation set:** it comes from the same three sources as the training data. The reviewer's hidden set is from different desks, screws and cameras. To get an idea of that gap, I also ran the model on 5 Wikimedia Commons photos it never saw (section 4).

## 3. Fitting the budget

| Step | What I did | Cost / gain (measured) |
| --- | --- | --- |
| Model size | nano instead of small | ~3× less compute; model step ~200 ms instead of ~600 ms |
| Input size | 640×640 letterbox | Smaller inputs (416–512) would be ~2× faster but lose the small screws photographed from 100 cm; 640 fits the budget, so it stays |
| Runtime | ONNX Runtime CPU, 2 intra-op threads, graph optimisation on; NMS in NumPy | No PyTorch in the image ({IMG_SIZE_NOTE}); startup about 2 s |
| JPEG decode | Pillow `draft()` decodes a 12 MP JPEG straight at 1/2–1/8 scale | Decode of a 12 MP JPEG: ~30 ms instead of ~250 ms full decode + resize |
| PNG decode | PNG has no draft mode; integer `reduce()` before the final resize | 12 MP PNG still costs ~{PNG_DECODE} ms to decode; PNG is the slow path |
| Warm-up | One dummy inference at startup | The first user image is not penalised |
| Concurrency | One worker, one image at a time behind a lock | Timings stay honest on 2 cores, memory stays flat |
| Quantisation | {INT8_NOTE} | |

How the time is reported: the page shows, per image, the time from "upload received" to "detections ready": decode + resize + model + NMS. Upload and drawing are not included. With several images it shows the average with the first left out.

## 4. Results

**Validation set (ONNX model as shipped, IoU 0.5):**

| Subset | Images | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | --- | --- | --- | --- | --- |
{VAL_TABLE}

Training curves: `docs/results.png`. Precision/recall curve: `docs/PR_curve.png`.

**Speed and memory (2 CPU cores, x86-64 Linux, Python 3.13, ONNX Runtime 1.20.1):**

{BENCH_TABLE}

I could not run the Docker image under `--cpus=2 --memory=1g` on Apple Silicon myself (my build machine had no access to Docker Hub). The same code and pinned packages were run natively on a 2-core machine. Apple M2 cores are faster than this machine's, so the reviewer should see equal or lower times.

**Out-of-distribution check on 5 unseen Wikimedia photos** (`docs/real_world_test/`, conf 0.35):

{OOD_TABLE}

## 5. Failure cases

Images with the most errors on the validation set are in `docs/failures/` (green = label, yellow = correct, red = false positive, magenta = missed).

{FAILURES}

## 6. Next steps

**With more time:**

1. **Take my own photos.** 150+ phone photos of my desk, at 30–100 cm, with nails, nuts, washers, coins and paper clips, labelled by hand. This is the biggest gap: none of the training sources has nails or paper clips, and none has very close shots.
2. **Hand-check the labels** of the source-B images I dropped, and put them back.
3. **Tiling (SAHI-style)** for 12 MP photos taken from 100 cm, where an M3 screw is only ~20 px after resizing to 640. Two or four tiles would fit the time budget only with an INT8 model.
4. **INT8 static quantisation** with calibration images, to make room for tiling.
5. **Hard-negative mining:** run the model on photos with no screws and add every false positive to training.

**For a live video feed on real edge hardware:**

* Use the NPU/GPU of the device (TensorRT, RKNN, Hailo, Core ML) instead of the CPU, and INT8.
* Lower the input to 416–512 and process every Nth frame, or run detection on keyframes and a light tracker (ByteTrack) in between, so each screw keeps its ID and the count does not flicker.
* Decode frames in hardware and avoid copies; budget per frame instead of per image.
* Smooth the count over a short window and only report when it is stable.
