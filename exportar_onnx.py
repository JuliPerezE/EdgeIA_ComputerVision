from ultralytics import YOLO

model = YOLO("runs/detect/modelo_workpiece-2/weights/best.pt")
model.export(format="onnx", simplify=True)  # genera best.onnx en la misma carpeta