# Dataset branch

Merged training/validation set for the screw detector (one class, `screw`), in YOLO format, plus `colab_train.sh` to train on a Colab GPU.
Built by the scripts on `main` (`training/get_data.sh`, `fix_head_boxes.py`, `flag_incomplete.py`, `add_roboflow_source.py`).

| Prefix | Source | Licence |
| --- | --- | --- |
| a_ | Counting Screws v8 (Roboflow Universe, capjamesg) | CC BY 4.0 |
| b_ | ScrewDetect (github.com/Abhishek8857/ScrewDetect), cleaned | MIT |
| c_ | bolts-washers v3 (Roboflow Universe, screwdetector-zc07z) | MIT |
| d_ | screw-nut-bolt v1 (Roboflow Universe, logesh-s-workspace) | CC BY 4.0 |
| e_ | Screw - Nut - Washer v1 (Roboflow Universe, alexiss-workspace-fznnn), random subset of 1,050 images | CC BY 4.0 |
| f_ | Screws and nuts v1 (Roboflow Universe, zians-workspace) | CC BY 4.0 |

| s_ | Synthetic copy-paste images (`make_synthetic.py`): screws, nuts and washers cut out of C, D and F and pasted on new backgrounds, catalog rows and close-ups. Training split only | derived from the above |

Only screws and bolts are labelled. Nuts, washers and other parts are left unlabelled on purpose, so the model learns they are not screws.
