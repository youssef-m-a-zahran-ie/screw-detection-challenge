#!/usr/bin/env bash
# Downloads the two public source datasets at pinned commits and builds data/screws.
set -euo pipefail
mkdir -p sources && cd sources
[ -d counting-screws ] || { git clone -q https://github.com/30002672/YOLO-V11-screw-detection counting-screws && git -C counting-screws checkout -q 70dc239aa99429b2d3924f662a5cde8a902a3eda; }
[ -d screwdetect ] || { git clone -q https://github.com/Abhishek8857/ScrewDetect screwdetect && git -C screwdetect checkout -q d3bcdd39af37924df7fdc32c6e6db45094c2c712; }
[ -d screw-detector ] || { git clone -q https://github.com/3bsalam-1/Screw-Detector screw-detector && git -C screw-detector checkout -q 9c604e2e92ac379060ae47ae39364daad58aa5cd; }
cd ..
python training/prepare_data.py --src_c sources/screw-detector/data/raw --src_a "sources/counting-screws/Counting Screws.v8i.yolov11" \
                                --src_b sources/screwdetect/data/processed/all --out data/screws
# NOTE: run training/fix_head_boxes.py and training/flag_incomplete.py next (see README)
# source-A-only view (used to train the helper "labeler" model)
rm -rf data/d1only
for s in train val; do
  mkdir -p data/d1only/images/$s data/d1only/labels/$s
  cp data/screws/images/$s/a_*.jpg data/d1only/images/$s/
  cp data/screws/labels/$s/a_*.txt data/d1only/labels/$s/
done
printf "path: $(pwd)/data/d1only\ntrain: images/train\nval: images/val\nnames:\n  0: screw\n" > data/d1only/data.yaml
echo "data ready: data/screws and data/d1only"
