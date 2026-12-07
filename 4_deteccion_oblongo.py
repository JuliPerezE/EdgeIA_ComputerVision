import glob
import math
import os
import re
import cv2
import numpy as np

# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================
CARPETA_RECORTES = "recortes"
CARPETA_SALIDA = "resultados_medicion"
ESCALA_RESIZE = 3
BORDE_PX = 15

# Filtros Paso 1 (aislar pieza)
AREA_MIN_PIEZA = 1000
EXTENT_MIN_PIEZA = 0.52
ASPECTO_MAX_PIEZA = 3.00

# Filtros Paso 2 (detectar oblongo)
AREA_MIN_OBLONGO = 350
AREA_MAX_OBLONGO = 870
SOLIDEZ_MIN_OBLONGO = 0.75
EXTENT_MIN_OBLONGO = 0.55
ASPECTO_MIN_OBLONGO = 1.0
ASPECTO_MAX_OBLONGO = 3.50

os.makedirs(CARPETA_SALIDA, exist_ok=True)


def orden_natural(texto):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", texto)]


def procesar_recorte(ruta_img):
    nombre = os.path.basename(ruta_img)
    base, _ = os.path.splitext(nombre)

    img_orig = cv2.imread(ruta_img)
    if img_orig is None:
        return {"archivo": nombre, "estado": "ERROR", "motivo": "No se pudo leer"}

    h_orig, w_orig = img_orig.shape[:2]

    img_up = cv2.resize(
        img_orig,
        None,
        fx=ESCALA_RESIZE,
        fy=ESCALA_RESIZE,
        interpolation=cv2.INTER_CUBIC,
    )
    img = cv2.copyMakeBorder(
        img_up, BORDE_PX, BORDE_PX, BORDE_PX, BORDE_PX, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    h, w = img.shape[:2]

    # Preprocesamiento
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(4, 4))
    gris_eq = clahe.apply(gris)
    blur = cv2.GaussianBlur(gris_eq, (3, 3), 0)

    otsu_val, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    umbral_usado = int(otsu_val * 0.70)
    _, thresh = cv2.threshold(blur, umbral_usado, 255, cv2.THRESH_BINARY)

    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
    cv2.imwrite(os.path.join(CARPETA_SALIDA, f"{base}_thresh.jpg"), thresh)

     # Máscara Paso 2 (umbral local para separar oblongo de óxido/sombras)
    thresh_oblongo = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 8
    )
    thresh_oblongo = cv2.morphologyEx(thresh_oblongo, cv2.MORPH_CLOSE, kernel, iterations=1)

    contornos, hierarchy = cv2.findContours(
        thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    img_resultado = img.copy()

    if hierarchy is None or len(contornos) == 0:
        cv2.imwrite(os.path.join(CARPETA_SALIDA, f"{base}_medicion.jpg"), img_resultado)
        return {
            "archivo": nombre,
            "estado": "NOK",
            "motivo": "Sin contornos",
            "otsu": otsu_val,
            "umbral": umbral_usado,
        }

    jerarquia = hierarchy[0]  # [Next, Prev, First_Child, Parent]



    # --------------------------------------------------------------------------
    # PASO 1: AISLAR PIEZA PRINCIPAL
    # --------------------------------------------------------------------------
    candidatos_pieza = []
    externos_rechazados = []

    for i, h_info in enumerate(jerarquia):
        if h_info[3] == -1:  # Contorno externo
            cnt = contornos[i]
            area = cv2.contourArea(cnt)
            if area < AREA_MIN_PIEZA:
                continue

            rect = cv2.minAreaRect(cnt)
            (_, _), (rw, rh), _ = rect
            if rw == 0 or rh == 0:
                continue

            aspecto = max(rw, rh) / min(rw, rh)
            extent = area / (rw * rh)

            if extent >= EXTENT_MIN_PIEZA and aspecto <= ASPECTO_MAX_PIEZA:
                candidatos_pieza.append((area, i, cnt, rect, aspecto, extent))
            else:
                externos_rechazados.append((area, i, aspecto, extent))

    if not candidatos_pieza:
        cv2.putText(
            img_resultado, "NOK | PASO 1 (Sin pieza valida)", (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1
        )
        cv2.imwrite(os.path.join(CARPETA_SALIDA, f"{base}_medicion.jpg"), img_resultado)
        return {
            "archivo": nombre,
            "dim_orig": f"{w_orig}x{h_orig}",
            "otsu": otsu_val,
            "umbral": umbral_usado,
            "estado": "NOK (Paso 1)",
            "rechazados_p1": externos_rechazados,
        }

    area_p, idx_pieza, cnt_pieza, rect_p, asp_p, ext_p = max(
        candidatos_pieza, key=lambda item: item[0]
    )
    M_p = cv2.moments(cnt_pieza)
    if M_p["m00"] == 0:
        return {"archivo": nombre, "estado": "NOK", "motivo": "Momento m00=0"}

    cx_p = int(M_p["m10"] / M_p["m00"])
    cy_p = int(M_p["m01"] / M_p["m00"])
    cv2.drawContours(img_resultado, [cnt_pieza], -1, (255, 180, 0), 2)

    # --------------------------------------------------------------------------
    # PASO 2: DETECTAR OBLONGO ADENTRO DE LA PIEZA
    # --------------------------------------------------------------------------
    candidatos_oblongo = []
    hijos_rechazados = []

    for i, h_info in enumerate(jerarquia):
        if h_info[3] == idx_pieza:  # Hijo directo de la pieza aislada
            cnt = contornos[i]
            area = cv2.contourArea(cnt)
            if area < 40:  # Ignorar ruido mínimo para no ensuciar el log
                continue

            hull = cv2.convexHull(cnt)
            area_hull = cv2.contourArea(hull)
            solidez = area / area_hull if area_hull > 0 else 0

            rect = cv2.minAreaRect(cnt)
            (_, _), (rw, rh), _ = rect
            if rw == 0 or rh == 0:
                continue

            aspecto = max(rw, rh) / min(rw, rh)
            extent = area / (rw * rh)

            if (
                area >= AREA_MIN_OBLONGO
                and area <= AREA_MAX_OBLONGO
                and solidez >= SOLIDEZ_MIN_OBLONGO
                and extent >= EXTENT_MIN_OBLONGO
                and ASPECTO_MIN_OBLONGO <= aspecto <= ASPECTO_MAX_OBLONGO
            ):
                candidatos_oblongo.append((area, cnt, rect, aspecto, solidez, extent))
            else:
                hijos_rechazados.append((area, aspecto, solidez, extent))

    if candidatos_oblongo:
        area_o, cnt_o, rect_o, asp_o, sol_o, ext_o = max(
            candidatos_oblongo, key=lambda item: item[3]
        )
        M_o = cv2.moments(cnt_o)
        cx_o = int(M_o["m10"] / M_o["m00"])
        cy_o = int(M_o["m01"] / M_o["m00"])

        dx = cx_o - cx_p
        dy = cy_o - cy_p
        angulo_deg = math.degrees(math.atan2(dy, dx))

        pick_x_px = round((cx_p - BORDE_PX) / ESCALA_RESIZE, 1)
        pick_y_px = round((cy_p - BORDE_PX) / ESCALA_RESIZE, 1)

        box = np.int32(cv2.boxPoints(rect_o))
        cv2.drawContours(img_resultado, [box], 0, (255, 0, 255), 2)
        cv2.circle(img_resultado, (cx_p, cy_p), 5, (0, 0, 255), -1)
        cv2.arrowedLine(
            img_resultado, (cx_p, cy_p), (cx_o, cy_o), (0, 255, 255), 2, tipLength=0.25
        )

        texto = f"OK | Pick:({pick_x_px},{pick_y_px}) | Ang:{angulo_deg:.1f}"
        cv2.putText(
            img_resultado, texto, (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1
        )
        cv2.imwrite(os.path.join(CARPETA_SALIDA, f"{base}_medicion.jpg"), img_resultado)

        return {
            "archivo": nombre,
            "dim_orig": f"{w_orig}x{h_orig}",
            "otsu": otsu_val,
            "umbral": umbral_usado,
            "estado": "OK",
            "pieza": (area_p, asp_p, ext_p),
            "oblongo": (area_o, asp_o, sol_o, ext_o),
            "pick": (pick_x_px, pick_y_px),
            "angulo": angulo_deg,
            "candidatos_ok": len(candidatos_oblongo),
        }

    cv2.putText(
        img_resultado, "NOK | SIN OBLONGO", (10, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1
    )
    cv2.imwrite(os.path.join(CARPETA_SALIDA, f"{base}_medicion.jpg"), img_resultado)

    return {
        "archivo": nombre,
        "dim_orig": f"{w_orig}x{h_orig}",
        "otsu": otsu_val,
        "umbral": umbral_usado,
        "estado": "NOK (Paso 2)",
        "pieza": (area_p, asp_p, ext_p),
        "hijos_rechazados": sorted(hijos_rechazados, key=lambda x: x[0], reverse=True),
    }


# ==============================================================================
# EJECUCIÓN EN LOTE
# ==============================================================================
rutas = sorted(
    glob.glob(os.path.join(CARPETA_RECORTES, "*.jpg"))
    + glob.glob(os.path.join(CARPETA_RECORTES, "*.png")),
    key=orden_natural,
)

if not rutas:
    print(f"❌ No se encontraron imágenes en '{CARPETA_RECORTES}/'.")
    exit()

resultados = [procesar_recorte(r) for r in rutas]

print("=" * 75)
print(f"🔎 PROCESADOS {len(resultados)} RECORTES DE '{CARPETA_RECORTES}/'")
print("=" * 75)

ok_list = []
nok_list = []

for r in resultados:
    if r["estado"] == "OK":
        ok_list.append(r)
        area_p, asp_p, ext_p = r["pieza"]
        area_o, asp_o, sol_o, ext_o = r["oblongo"]
        px, py = r["pick"]
        print(
            f"✅ {r['archivo']} ({r['dim_orig']} px) | Umbral: {r['umbral']} (Otsu {r['otsu']:.0f})"
        )
        print(
            f"   Pieza -> Area:{area_p:.0f} | Asp:{asp_p:.2f} | Ext:{ext_p:.2f}"
        )
        print(
            f"   Oblongo -> Area:{area_o:.0f} | Asp:{asp_o:.2f} | Sol:{sol_o:.2f} | Ext:{ext_o:.2f} "
            f"(Cands:{r['candidatos_ok']})"
        )
        print(f"   Pick: ({px}, {py}) | Rz: {r['angulo']:.1f}°")
    else:
        nok_list.append(r)
        print(
            f"❌ {r['archivo']} ({r.get('dim_orig', '?')} px) | {r['estado']} | "
            f"Umbral: {r.get('umbral', '?')}"
        )
        if "pieza" in r:
            area_p, asp_p, ext_p = r["pieza"]
            print(f"   Pieza -> Area:{area_p:.0f} | Asp:{asp_p:.2f} | Ext:{ext_p:.2f}")
        if "rechazados_p1" in r and r["rechazados_p1"]:
            for area_r, idx_r, asp_r, ext_r in r["rechazados_p1"][:3]:
                print(
                    f"   ↳ Contorno ext rechazado #{idx_r}: Area={area_r:.0f} | Asp={asp_r:.2f} | Ext={ext_r:.2f}"
                )
        if "hijos_rechazados" in r:
            if not r["hijos_rechazados"]:
                print("   ↳ Sin agujeros internos >= 40 px (pieza invertida o umbral muy alto/bajo).")
            for area_h, asp_h, sol_h, ext_h in r["hijos_rechazados"][:4]:
                print(
                    f"   ↳ Hijo rechazado: Area={area_h:.0f} | Asp={asp_h:.2f} | Sol={sol_h:.2f} | Ext={ext_h:.2f}"
                )
    print("-" * 75)

print("Filtro:", EXTENT_MIN_PIEZA, ASPECTO_MIN_OBLONGO)

# Resumen estadístico para calibrar umbrales
print(f"📊 RESUMEN: {len(ok_list)} OK | {len(nok_list)} NOK | Guardado en '{CARPETA_SALIDA}/'")
if ok_list:
    asps_o = [r["oblongo"][1] for r in ok_list]
    sols_o = [r["oblongo"][2] for r in ok_list]
    exts_o = [r["oblongo"][3] for r in ok_list]
    areas_o = [r["oblongo"][0] for r in ok_list]
    print(
        f"📐 Rango en piezas OK -> Area:[{min(areas_o):.0f}..{max(areas_o):.0f}] | "
        f"Asp:[{min(asps_o):.2f}..{max(asps_o):.2f}] | "
        f"Sol:[{min(sols_o):.2f}..{max(sols_o):.2f}] | "
        f"Ext:[{min(exts_o):.2f}..{max(exts_o):.2f}]"
    )