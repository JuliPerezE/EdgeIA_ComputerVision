from ultralytics import YOLO

# 1. Cargar el modelo preentrenado YOLOv8 Nano
model = YOLO("yolov8n.pt")

# 2. Entreno con las piezas de interés
print("Iniciando entrenamiento del detector de piezas...")
results = model.train(
    data="workpiece-detection-1/data.yaml",  # Ruta al data.yaml generado con Roboflow
    epochs=50,                               # 50 épocas
    imgsz=640,                               # Resolución de 640 nativa de YOLO
    name="modelo_workpiece-2"                  # Carpeta donde se guardará la IA
)

print("\n ¡Entrenamiento completado!")
print("El cerebro entrenado de la pieza quedó en: runs/detect/modelo_workpiece/weights/best.pt")