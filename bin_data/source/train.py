from huggingface_hub import hf_hub_download
from ultralytics import YOLO

weights = hf_hub_download("RoyRud1902/yolo11n-text", "best.pt")
model = YOLO(weights)

def main(): 
    model.train(
    data="bin_data/configs/data.yaml",
    imgsz=960,
    batch=16,
    epochs=6,
    patience=15,
    fliplr=0.0,
    workers=8,
    cache="ram",
    device=0,
)
    
if __name__ == "__main__":
    main()