from ultralytics import YOLO

# Load a model
model = YOLO('yolo11s.pt')  # Load a pretrained model

model.train(data='dataset_custom.yaml', epochs=20, imgsz=640,device ='cpu')  # Train the model

