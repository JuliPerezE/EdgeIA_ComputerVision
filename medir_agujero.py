import cv2
import numpy as np

# 1. Cargar la foto recortada por YOLO
img = cv2.imread("recortes/pieza_recortada_1.jpg")
if img is None:
  print("❌ Error: No se encontró 'pieza_recortada_1.jpg'.")
  exit()

h, w = img.shape[:2]

gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gris, (5, 5), 0)

# Binarización para resaltar orificios
_, thresh = cv2.threshold(blur, 100, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# 2. Detección de contornos con árbol de jerarquía (RETR_TREE)
contornos, hierarchy = cv2.findContours(
    thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
)

candidatos_agujeros = []

if hierarchy is not None:
  for i, cnt in enumerate(contornos):
    parent = hierarchy[0][i][3]

    # 🎯 Filtrar solo contornos hijos (perforaciones DENTRO de la pieza)
    if parent != -1:
      area = cv2.contourArea(cnt)
      perimetro = cv2.arcLength(cnt, True)
      if perimetro == 0:
        continue

      (x, y), radio = cv2.minEnclosingCircle(cnt)
      circularidad = (4 * np.pi * area) / (perimetro**2)

      # Descartar ruido minúsculo (área > 12 px) y bordes exteriores (radio < 35% del ancho)
      if area > 12 and radio < (w * 0.35) and circularidad > 0.30:
        candidatos_agujeros.append(
            (area, cnt, (int(x), int(y)), radio, circularidad)
        )

img_resultado = img.copy()

# Configuración de inspección
PX_A_MM = 0.33  # Calibración px -> mm para el sensor
TOLERANCIA_MM = 1.5
todas_ok = True

print(
    f"📊 Se detectaron {len(candidatos_agujeros)} orificios internos en la"
    " pieza:"
)
print("-" * 55)

for i, agujero in enumerate(candidatos_agujeros):
  area, cnt, centro, radio, circ = agujero
  diametro_px = radio * 2
  diametro_mm = diametro_px * PX_A_MM

  # Definir medida nominal según tamaño del orificio (Grande vs Pequeño)
  diametro_nominal = 12.0 if area > 100 else 3.0

  es_ok = abs(diametro_mm - diametro_nominal) <= TOLERANCIA_MM
  if not es_ok:
    todas_ok = False

  color = (0, 255, 0) if es_ok else (0, 0, 255)  # Verde = OK | Rojo = NOK
  estado_str = "OK" if es_ok else "NOK"

  # Dibujar contorno y centro del orificio
  cv2.circle(img_resultado, centro, int(radio), color, 1)
  cv2.circle(img_resultado, centro, 1, (255, 255, 255), -1)

  # Etiqueta con número de orificio y medida
  texto = f"#{i+1}:{diametro_mm:.1f}mm"
  cv2.putText(
      img_resultado,
      texto,
      (centro[0] - 15, centro[1] - 5),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.3,
      color,
      1,
  )

  print(
      f"  📍 Agujero #{i+1} -> Centro: {centro} | Área: {area:.1f}px | Diámetro:"
      f" {diametro_mm:.2f}mm [{estado_str}]"
  )

# Estado global de la pieza
estado_general = "PIEZA ACEPTADA [OK]" if todas_ok else "PIEZA RECHAZADA [NOK]"
color_general = (0, 255, 0) if todas_ok else (0, 0, 255)
cv2.putText(
    img_resultado,
    estado_general,
    (5, h - 5),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.35,
    color_general,
    1,
)

print("-" * 55)
print(f"🏁 Resultado Global Inspección: {estado_general}")

cv2.imwrite("medicion_final.jpg", img_resultado)
print("📐 Resultado multicota guardado en 'medicion_final.jpg'")