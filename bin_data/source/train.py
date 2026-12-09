from huggingface_hub import hf_hub_download
from ultralytics import YOLO

weights = hf_hub_download("RoyRud1902/yolo11n-text", "best.pt")
model = YOLO(weights)

def main(): 
    model.train(data="configs/data.yaml", imgsz=640, epochs=50, patience=15, workers=0, device=0)
    
if __name__ == "__main__":
    main()