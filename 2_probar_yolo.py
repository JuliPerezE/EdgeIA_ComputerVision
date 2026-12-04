import glob
import os
import random
import cv2
from ultralytics import YOLO

# Definir y crear la carpeta de salida
CARPETA_SALIDA = "recortes"
os.makedirs(CARPETA_SALIDA, exist_ok=True)

# 0. Limpiar recortes de ejecuciones anteriores
recortes_viejos = glob.glob(os.path.join(CARPETA_SALIDA, "pieza_recortada_*.jpg"))
if recortes_viejos:
  print(f"Limpiando {len(recortes_viejos)} recortes anteriores...")
  for f in recortes_viejos:
    try:
      os.remove(f)
    except Exception as e:
      print(f"⚠️ No se pudo eliminar {f}: {e}")

# 1. Cargar el modelo entrenado
model = YOLO("runs/detect/modelo_workpiece-2/weights/best.pt")

# 2. Buscar imagen al azar del dataset de validación de 50 imagenes tomadas en planta
dataset_dir = "Workpiece-detection-1/train/images"

fotos = [
    f for f in os.listdir(dataset_dir) if f.endswith((".jpg", ".png", ".jpeg"))
]
foto_azar = random.choice(fotos)
foto_prueba = os.path.join(dataset_dir, foto_azar)

print(f"\n Probando detección sobre imagen aleatoria: {foto_azar}")

# 3. Detectar piezas con la IA
results = model(foto_prueba)

# 4. Leer imagen original y recortar cada pieza (ROI)
img_original = cv2.imread(foto_prueba)

for i, box in enumerate(results[0].boxes):
  x1, y1, x2, y2 = map(int, box.xyxy[0])
  pieza_recortada = img_original[y1:y2, x1:x2]
  ruta_recorte = os.path.join(CARPETA_SALIDA, f"pieza_recortada_{i+1}.jpg")
  cv2.imwrite(ruta_recorte, pieza_recortada)
  print(f"✅ Pieza {i+1} recortada -> pieza_recortada_{i+1}.jpg")

# 5. Guardar foto general con las cajas pintadas
res_plotted = results[0].plot()
cv2.imwrite("resultado_deteccion.jpg", res_plotted)
print("Foto con detecciones guardada en resultado_deteccion.jpg")