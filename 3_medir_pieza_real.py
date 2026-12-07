import FreeCAD
import Part

# 1. Cargar el archivo STEP
pieza = Part.read("Pieza02-OK.stp")

# 2. Inspeccionar automáticamente las caras
print("🔍 --- REPORTE AUTOMÁTICO DE ORIFICIOS ---")
for i, face in enumerate(pieza.Faces):
  # Si la cara es un cilindro, es un agujero circular
  if hasattr(face.Surface, "Radius"):
    radio = face.Surface.Radius
    diametro = radio * 2
    centro = face.CenterOfMass
    print(
        f"📍 Agujero Cilíndrico #{i+1}: Diámetro = {diametro:.2f} mm | Centro"
        f" X={centro.x:.2f}, Y={centro.y:.2f}, Z={centro.z:.2f}"
    )