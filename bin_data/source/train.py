from ultralytics import YOLO

model = YOLO("yolo11n.pt") 
model.train(data="data.yaml", imgsz=640, epochs=100, batch=16, patience=20)