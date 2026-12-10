# Visual Subsystem

Detects the printed label on each drawer of the parts cabinet and identifies it as one of **30 bin classes** (`20` resistor values and `10` capacitor values) using a YOLO11n convolutional object detector, fine-tuned from a pretrained text detector and exported to ONNX for the Raspberry Pi.

## Pipeline Flow
1. **Word detection and grouping (`source/autolabel.py` -> `source/autolabel_merge.py`):** Runs the pretrained text detector (`best.pt`) on each photo to find individual words, then merges nearby words into one box per bin label. Distances are measured in multiples of text height, so grouping works at any camera distance.
2. **Labeling (`labels_old/` -> `labels/`):** The first labels classified each box with OCR, which misread about 14% of labels (for example 0.33 µF as 3.3 µF) and missed many others. The final labels instead assign each box a class by its position in the fixed 5 × 8 cabinet layout, about doubling the labels per image (~10 -> ~21).
3. **Training and evaluation (`source/train.py` + `configs/data.yaml`):** Fine-tunes YOLO11n at `imgsz=1280` with mirroring off (`fliplr=0.0`) for 20 epochs, saves the best checkpoint, and reports precision, recall and mAP on the validation set (mAP@0.5 **0.991**, mAP@0.5:0.95 **0.978**, best F1 **0.98** at confidence 0.52).
4. **Deployment (`export_pi.py`):** Exports the best checkpoint to ONNX at 1280 with NMS built in, so the Raspberry Pi needs only ONNX Runtime. Each detection comes back as `x1, y1, x2, y2, score, class_id`.

## Directory Structure

### `configs/`
- `data.yaml`: Dataset path, train/val folders, and the 30 class names (IDs 0–19 resistors, 20–29 capacitors).

### `images/`
- `train/`: 6,856 training photos (`.jpeg`, 1080 × 1920) from video of the cabinet at varying distances, angles and lighting.
- `val/`: 1,254 validation photos, kept as one continuous stretch of frames (7801–9054) so near-identical frames don't appear in both sets.

### `labels/`
- `train/`, `val/`: Final YOLO labels, one `.txt` per image with one line per visible bin label: `<class id> <x center> <y center> <width> <height>` (0–1, relative to image size).

### `labels_old/`
- `train/`, `val/`: Original OCR-based labels, kept for comparison.
- `needs_review.txt`: 75 images (mostly very dark, blurry or extreme close-ups) that could not be relabeled and have no file in `labels/`. Remove these from `images/` before training.

### `source/`
- `autolabel.py`: Runs the text detector to produce word-level boxes.
- `autolabel_merge.py`: Merges word boxes into label boxes and classifies them with OCR.
- `train.py`: Training script (pretrained text detector -> 30-class bin detector).

### `runs/`
- `train24/`: Final model. `weights/best.pt` and `last.pt`, metric curves (`BoxF1_curve.png`, `BoxPR_curve.png`, `BoxP_curve.png`, `BoxR_curve.png`), confusion matrix, and `results.csv`.
- `train9` … `train23/`: Earlier and test runs.
- `merged_preview/`, `merged_preview_val/`: Autolabel previews with boxes drawn on. For checking only; never train on these.

### Root files
- `export_pi.py`: ONNX export for the Raspberry Pi.
- `best.pt`: Pretrained YOLO11n text detector (`RoyRud1902/yolo11n-text`), used by the autolabel scripts and as the training starting point.
- `yolo11n.pt`: Stock YOLO11n weights (not used by the final model).
