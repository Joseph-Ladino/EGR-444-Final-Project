from ultralytics import YOLO
from pathlib import Path

model = YOLO("best.pt")

# Process folder of images
results = model.predict(
    source="./jpgs",
    conf=0.25,
    iou=0.4,
    device="cpu",
    # stream=True,
    save=True,  # Save annotated images
    save_txt=True,  # Save YOLO format labels
    name="labels", # Subfolder
)