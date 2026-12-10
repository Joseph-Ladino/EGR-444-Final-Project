# Export the trained yolov8 model to onnx for rapsberry pi
from ultralytics import YOLO

model = YOLO("bin_data/runs/train24/weights/best.pt")
model.export(
    format="onnx",
    imgsz=1280,    # same size trained
    nms=True,      # build NMS into the .onnx file
    conf=0.25,     # confidence cutoff used by built-in NMS
    batch=1,
)