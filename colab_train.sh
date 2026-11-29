#!/usr/bin/env bash
# Trains the screw detector on a Colab GPU from the 'dataset' branch of this repository.
# Usage in a Colab cell (GPU runtime):
#   v2: !git clone -q --depth 1 -b dataset https://github.com/youssef-m-a-zahran-ie/screw-detection-challenge d && bash d/colab_train.sh
#   v3: ... && MODEL=d/weights/screw_v2_best.pt EPOCHS=35 LR0=0.004 NAME=screw_v3 bash d/colab_train.sh
set -e
cd /content
pip -q install ultralytics==8.4.220 onnx onnxslim > /dev/null
DATA=/content/d/data/screws
printf "path: $DATA\ntrain: images/train\nval: images/val\nnames:\n  0: screw\n" > $DATA/data.yaml
EPOCHS=${EPOCHS:-60}
MODEL=${MODEL:-yolo11n.pt}
NAME=${NAME:-screw_v2}
LR0=${LR0:-0.01}
yolo detect train model=$MODEL data=$DATA/data.yaml epochs=$EPOCHS imgsz=640 batch=32 device=0 workers=4 \
  patience=20 project=/content/runs name=$NAME exist_ok=True lr0=$LR0 seed=0 \
  degrees=10 fliplr=0.5 flipud=0.5 hsv_v=0.5 scale=0.6 mosaic=1.0 close_mosaic=10 cache=ram plots=True 2>&1 | tail -40
cp /content/runs/$NAME/weights/best.pt /content/${NAME}_best.pt
cp /content/runs/$NAME/results.csv /content/${NAME}_results.csv
echo TRAINING_DONE
