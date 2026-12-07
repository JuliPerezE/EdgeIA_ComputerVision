import math
import os
import random
import time
from operator import itemgetter
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

# ==============================================================================
# RUTAS (según 2_probar_yolo.py y train_piezas)
# ==============================================================================
MODEL_PATH = "runs/detect/modelo_workpiece-2/weights/best.pt"
DATASET_DIR = "Workpiece-detection-1/train/images"
RESULTS_CSV = "runs/detect/modelo_workpiece-2/results.csv"
RESULTS_PNG = "runs/detect/modelo_workpiece-2/results.png"

# Parámetros fijos de preprocesamiento (de medir_pieza.py)
ESCALA_RESIZE = 3
BORDE_PX = 15

st.set_page_config(
    page_title="EdgeIA Vision - Bin Picking",
    page_icon="🤖",
    layout="wide",
)


@st.cache_resource
def cargar_modelo(ruta_modelo: str):
    return YOLO(ruta_modelo)


def procesar_recorte_exacto(img_orig, params):
    """Replica exactamente la lógica calibrada de medir_pieza.py en memoria."""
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

    # Preprocesamiento exacto de medir_pieza.py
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

    thresh_oblongo = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 8
    )
    thresh_oblongo = cv2.morphologyEx(thresh_oblongo, cv2.MORPH_CLOSE, kernel, iterations=1)

    contornos, hierarchy = cv2.findContours(
        thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    img_resultado = img.copy()

    if hierarchy is None or len(contornos) == 0:
        cv2.putText(
            img_resultado, "NOK | Sin contornos", (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1,
        )
        return {
            "estado": "NOK",
            "motivo": "Sin contornos",
            "area_p": 0, "area_o": 0, "asp_o": 0.0, "sol_o": 0.0, "ext_o": 0.0,
            "pick_local": None, "rz": None,
            "img_anotada": img_resultado, "thresh": thresh, "thresh_oblongo": thresh_oblongo,
        }

    jerarquia = hierarchy.reshape(-1, 4)  # columnas: Next, Prev, First_Child, Parent

    # --------------------------------------------------------------------------
    # PASO 1: AISLAR PIEZA PRINCIPAL
    # --------------------------------------------------------------------------
    candidatos_pieza = []
    for i, (_, _, _, parent_idx) in enumerate(jerarquia):
        if parent_idx == -1:  # Contorno externo
            cnt = contornos[i]
            area = cv2.contourArea(cnt)
            if area < params["area_min_p"]:
                continue
            rect = cv2.minAreaRect(cnt)
            (_, _), (rw, rh), _ = rect
            if rw == 0 or rh == 0:
                continue
            aspecto = max(rw, rh) / min(rw, rh)
            extent = area / (rw * rh)
            if extent >= params["ext_min_p"] and aspecto <= params["asp_max_p"]:
                candidatos_pieza.append((area, i, cnt, rect, aspecto, extent))

    if not candidatos_pieza:
        cv2.putText(
            img_resultado, "NOK | PASO 1 (Sin pieza valida)", (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1,
        )
        return {
            "estado": "NOK (Paso 1)",
            "motivo": "Paso 1: Sin pieza válida",
            "area_p": 0, "area_o": 0, "asp_o": 0.0, "sol_o": 0.0, "ext_o": 0.0,
            "pick_local": None, "rz": None,
            "img_anotada": img_resultado, "thresh": thresh, "thresh_oblongo": thresh_oblongo,
        }

    area_p, idx_pieza, cnt_pieza, rect_p, asp_p, ext_p = max(
        candidatos_pieza, key=itemgetter(0)
    )
    M_p = cv2.moments(cnt_pieza)
    if M_p["m00"] == 0:
        return {
            "estado": "NOK",
            "motivo": "Momento m00=0",
            "area_p": area_p, "area_o": 0, "asp_o": 0.0, "sol_o": 0.0, "ext_o": 0.0,
            "pick_local": None, "rz": None,
            "img_anotada": img_resultado, "thresh": thresh, "thresh_oblongo": thresh_oblongo,
        }

    cx_p = int(M_p["m10"] / M_p["m00"])
    cy_p = int(M_p["m01"] / M_p["m00"])
    cv2.drawContours(img_resultado, [cnt_pieza], -1, (255, 180, 0), 2)

    # --------------------------------------------------------------------------
    # PASO 2: DETECTAR OBLONGO ADENTRO DE LA PIEZA
    # --------------------------------------------------------------------------
    candidatos_oblongo = []
    hijos_rechazados = []

    for i, (_, _, _, parent_idx) in enumerate(jerarquia):
        if parent_idx == idx_pieza:  # Hijo directo de la pieza aislada
            cnt = contornos[i]
            area = cv2.contourArea(cnt)
            if area < 40:
                continue
            hull = cv2.convexHull(cnt)
            area_hull = cv2.contourArea(hull)
            solidez = area / area_hull if area_hull > 0 else 0.0

            rect = cv2.minAreaRect(cnt)
            (_, _), (rw, rh), _ = rect
            if rw == 0 or rh == 0:
                continue
            aspecto = max(rw, rh) / min(rw, rh)
            extent = area / (rw * rh)

            if (
                params["area_min_o"] <= area <= params["area_max_o"]
                and solidez >= params["sol_min_o"]
                and extent >= params["ext_min_o"]
                and params["asp_min_o"] <= aspecto <= params["asp_max_o"]
            ):
                candidatos_oblongo.append((area, cnt, rect, aspecto, solidez, extent))
            else:
                hijos_rechazados.append((area, aspecto, solidez, extent))

    if candidatos_oblongo:
        area_o, cnt_o, rect_o, asp_o, sol_o, ext_o = max(
            candidatos_oblongo, key=itemgetter(3)
        )
        M_o = cv2.moments(cnt_o)
        if M_o["m00"] == 0:
            return {
                "estado": "NOK (Paso 2)",
                "motivo": "Momento m00=0 en oblongo",
                "area_p": area_p, "area_o": 0, "asp_o": 0.0, "sol_o": 0.0, "ext_o": 0.0,
                "pick_local": None, "rz": None,
                "img_anotada": img_resultado, "thresh": thresh, "thresh_oblongo": thresh_oblongo,
            }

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
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1,
        )

        return {
            "estado": "OK",
            "motivo": "Aprobada",
            "area_p": area_p,
            "area_o": area_o,
            "asp_o": asp_o,
            "sol_o": sol_o,
            "ext_o": ext_o,
            "pick_local": (pick_x_px, pick_y_px),
            "rz": angulo_deg,
            "cands_ok": len(candidatos_oblongo),
            "img_anotada": img_resultado,
            "thresh": thresh,
            "thresh_oblongo": thresh_oblongo,
        }

    cv2.putText(
        img_resultado, "NOK | SIN OBLONGO", (10, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1,
    )
    if hijos_rechazados:
        area_m, asp_m, sol_m, ext_m = max(hijos_rechazados, key=itemgetter(0))
        motivo = (
            f"Paso 2: Mejor hijo Area={area_m:.0f}, "
            f"Asp={asp_m:.2f}, Sol={sol_m:.2f}, Ext={ext_m:.2f}"
        )
    else:
        motivo = "Paso 2: Sin agujeros internos >= 40 px"

    return {
        "estado": "NOK (Paso 2)",
        "motivo": motivo,
        "area_p": area_p,
        "area_o": 0, "asp_o": 0.0, "sol_o": 0.0, "ext_o": 0.0,
        "pick_local": None, "rz": None,
        "img_anotada": img_resultado,
        "thresh": thresh,
        "thresh_oblongo": thresh_oblongo,
    }


# ==============================================================================
# INTERFAZ STREAMLIT
# ==============================================================================
st.title("🤖 EdgeIA Vision — Inspección 2D y Pick Point")

with st.sidebar:
    st.header("1. Imagen de prueba")
    modo_origen = st.radio("Fuente", ["Dataset (batch 50 fotos)", "Subir imagen"])
    img_bgr = None
    nombre_img = ""

    if modo_origen == "Dataset (batch 50 fotos)":
        if os.path.exists(DATASET_DIR):
            fotos = sorted(
                [
                    f for f in os.listdir(DATASET_DIR)
                    if f.lower().endswith((".jpg", ".png", ".jpeg"))
                ]
            )
            if fotos:
                if "foto_actual" not in st.session_state or st.session_state.foto_actual not in fotos:
                    st.session_state.foto_actual = random.choice(fotos)

                if st.button("🎲 Elegir imagen aleatoria", use_container_width=True):
                    st.session_state.foto_actual = random.choice(fotos)

                sel = st.selectbox(
                    "Imagen seleccionada",
                    fotos,
                    index=fotos.index(st.session_state.foto_actual),
                    format_func=lambda f: f"Foto {fotos.index(f) + 1}",  # <--- opcional: también en el menú
                )
                st.session_state.foto_actual = sel
                ruta_foto = os.path.join(DATASET_DIR, sel)
                img_bgr = cv2.imread(ruta_foto)
                nombre_img = f"Foto {fotos.index(sel) + 1}"    
            else:
                st.warning(f"No hay imágenes en '{DATASET_DIR}'.")
        else:
            st.warning(f"No existe la carpeta '{DATASET_DIR}'.")
    else:
        archivo = st.file_uploader("Subir imagen (.jpg / .png)", type=["jpg", "jpeg", "png"])
        if archivo is not None:
            bytes_img = np.asarray(bytearray(archivo.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(bytes_img, cv2.IMREAD_COLOR)
            nombre_img = archivo.name

    st.divider()
    st.header("2. YOLO y Prioridad")
    conf_yolo = st.slider("Confianza mínima YOLO", 0.10, 0.95, 0.25, 0.05)
    criterio_pick = st.selectbox(
        "Criterio Pieza #1 (sin Z 3D)",
        ["Mayor confianza YOLO", "Mayor área de pieza (proxy Z más alto)"],
    )

    st.divider()
    st.header("3. Filtros calibrados (medir_pieza.py)")
    with st.expander("Paso 1: Aislar pieza", expanded=False):
        area_min_p = st.slider("Área mínima pieza", 500, 5000, 1000, 100)
        ext_min_p = st.slider("Extent mínimo pieza", 0.30, 0.80, 0.52, 0.02)
        asp_max_p = st.slider("Aspecto máximo pieza", 1.50, 5.00, 3.00, 0.10)

    area_min_o = st.slider("Área mínima oblongo", 200, 700, 350, 10)
    area_max_o = st.slider("Área máxima oblongo", 600, 1500, 870, 10)
    sol_min_o = st.slider("Solidez mínima oblongo", 0.50, 0.99, 0.75, 0.01)
    ext_min_o = st.slider("Extent mínimo oblongo", 0.40, 0.95, 0.55, 0.01)
    asp_min_o = st.slider("Aspecto mínimo oblongo", 1.00, 2.50, 1.00, 0.05)
    asp_max_o = st.slider("Aspecto máximo oblongo", 2.00, 5.00, 3.50, 0.10)

    params_medicion = {
        "area_min_p": area_min_p,
        "ext_min_p": ext_min_p,
        "asp_max_p": asp_max_p,
        "area_min_o": area_min_o,
        "area_max_o": area_max_o,
        "sol_min_o": sol_min_o,
        "ext_min_o": ext_min_o,
        "asp_min_o": asp_min_o,
        "asp_max_o": asp_max_o,
    }

tab_insp, tab_train = st.tabs(
    ["🔎 Operación e Inspección", "📈 Métricas del Modelo (train_piezas)"]
)

# ==============================================================================
# PESTAÑA 1: OPERACIÓN E INSPECCIÓN
# ==============================================================================
with tab_insp:
    if img_bgr is None:
        st.info("Seleccioná o subí una imagen en la barra lateral para iniciar.")
    elif not os.path.exists(MODEL_PATH):
        st.error(f"No se encontró el modelo YOLO en '{MODEL_PATH}'.")
    else:
        modelo = cargar_modelo(MODEL_PATH)
        t0 = time.perf_counter()
        resultados_yolo = modelo.predict(img_bgr, conf=conf_yolo, verbose=False)
        res_yolo = next(iter(resultados_yolo))

        h_img, w_img = img_bgr.shape[:2]
        img_completa = img_bgr.copy()
        registros = []

        for idx, box in enumerate(res_yolo.boxes, start=1):
            x1, y1, x2, y2 = map(int, box.xyxy.squeeze().tolist())
            conf = float(box.conf.item())

            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(w_img, x2), min(h_img, y2)
            recorte = img_bgr[y1c:y2c, x1c:x2c]
            if recorte.size == 0:
                continue

            res = procesar_recorte_exacto(recorte, params_medicion)

            if res["estado"] == "OK":
                px_loc, py_loc = res["pick_local"]
                px_global = round(x1c + px_loc, 1)
                py_global = round(y1c + py_loc, 1)
                px_int, py_int = int(round(px_global)), int(round(py_global))

                cv2.rectangle(img_completa, (x1c, y1c), (x2c, y2c), (0, 200, 0), 2)
                rad = math.radians(res["rz"])
                dx = int(28 * math.cos(rad))
                dy = int(28 * math.sin(rad))
                cv2.arrowedLine(
                    img_completa,
                    (px_int, py_int),
                    (px_int + dx, py_int + dy),
                    (0, 255, 255),
                    2,
                    tipLength=0.3,
                )
                cv2.circle(img_completa, (px_int, py_int), 5, (0, 0, 255), -1)
                cv2.putText(
                    img_completa, f"#{idx} OK", (x1c, max(15, y1c - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2,
                )
            else:
                px_global, py_global = None, None
                cv2.rectangle(img_completa, (x1c, y1c), (x2c, y2c), (0, 0, 220), 2)
                cv2.putText(
                    img_completa, f"#{idx} NOK", (x1c, max(15, y1c - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 220), 2,
                )

            registros.append(
                {
                    "ID": idx,
                    "Estado": res["estado"],
                    "Conf_YOLO": round(conf, 3),
                    "Pick_X": px_global,
                    "Pick_Y": py_global,
                    "Rz_deg": round(res["rz"], 1) if res["rz"] is not None else None,
                    "Area_Pieza": int(res["area_p"]),
                    "Area_Oblongo": int(res["area_o"]),
                    "Asp_Oblongo": round(res["asp_o"], 2),
                    "Sol_Oblongo": round(res["sol_o"], 2),
                    "Ext_Oblongo": round(res["ext_o"], 2),
                    "Motivo": res["motivo"],
                    "_recorte_anotado": res["img_anotada"],
                    "_thresh": res["thresh"],
                    "_thresh_oblongo": res["thresh_oblongo"],
                    "_bbox": (x1c, y1c, x2c, y2c),
                }
            )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        ok_list = [r for r in registros if r["Estado"] == "OK"]
        nok_list = [r for r in registros if r["Estado"] != "OK"]

        pieza_top = None
        if ok_list:
            if criterio_pick == "Mayor confianza YOLO":
                pieza_top = max(ok_list, key=lambda r: r["Conf_YOLO"])
            else:
                pieza_top = max(ok_list, key=lambda r: r["Area_Pieza"])

            bx1, by1, bx2, by2 = pieza_top["_bbox"]
            h_comp, _ = img_completa.shape[:2]
            cv2.rectangle(img_completa, (bx1, by1), (bx2, by2), (255, 255, 0), 3)
            cv2.putText(
                img_completa,
                f"PICK #1 (ID {pieza_top['ID']})",
                (bx1, min(h_comp - 8, by2 + 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2,
            )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Detectadas YOLO", len(registros))
        c2.metric("Aptas (OK)", len(ok_list))
        c3.metric("Descartadas (NOK)", len(nok_list))
        c4.metric("Tiempo de ciclo", f"{dt_ms:.0f} ms")

        st.divider()

        col_izq, col_der = st.columns([1.6, 1])
        with col_izq:
            st.subheader(f"Detección general — {nombre_img}")
            st.image(img_completa, channels="BGR", use_container_width=True)

        with col_der:
            st.subheader("🎯 Pieza #1 (Objetivo Robot)")
            if pieza_top is not None:
                st.image(
                    pieza_top["_recorte_anotado"],
                    channels="BGR",
                    caption=f"ID #{pieza_top['ID']} | Confianza: {pieza_top['Conf_YOLO']}",
                    use_container_width=True,
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Pick X (px)", pieza_top["Pick_X"])
                m2.metric("Pick Y (px)", pieza_top["Pick_Y"])
                m3.metric("Rz (°)", f"{pieza_top['Rz_deg']}°")
                st.caption("Z real: pendiente de nube 3D (usando criterio 2D seleccionado).")
                st.code(
                    f"PICK_CMD | ID={pieza_top['ID']} | X={pieza_top['Pick_X']} | "
                    f"Y={pieza_top['Pick_Y']} | Rz={pieza_top['Rz_deg']}",
                    language="text",
                )
            else:
                st.warning("No hay ninguna pieza OK en esta imagen con los filtros actuales.")

        st.divider()

        st.subheader("📊 Detalle de piezas detectadas")
        if registros:
            cols_visibles = [
                "ID", "Estado", "Conf_YOLO", "Pick_X", "Pick_Y", "Rz_deg",
                "Area_Pieza", "Area_Oblongo", "Asp_Oblongo", "Sol_Oblongo",
                "Ext_Oblongo", "Motivo",
            ]
            st.dataframe(pd.DataFrame(registros)[cols_visibles], use_container_width=True, hide_index=True)

            with st.expander("🔍 Inspector de recorte y máscaras (Paso 1 y Paso 2)"):
                id_sel = st.selectbox("Elegir ID de pieza", [r["ID"] for r in registros])
                r_sel = next(r for r in registros if r["ID"] == id_sel)
                ic1, ic2, ic3 = st.columns(3)
                ic1.image(r_sel["_recorte_anotado"], channels="BGR", caption="Recorte anotado", use_container_width=True)
                ic2.image(r_sel["_thresh"], caption="Máscara Otsu (0.70)", use_container_width=True)
                ic3.image(r_sel["_thresh_oblongo"], caption="Máscara Adaptativa", use_container_width=True)
        else:
            st.info("YOLO no detectó piezas en esta imagen.")

# ==============================================================================
# PESTAÑA 2: MÉTRICAS DEL MODELO (train_piezas)
# ==============================================================================
with tab_train:
    st.subheader("Resumen de entrenamiento — train_piezas")
    if os.path.exists(RESULTS_CSV):
        df_res = pd.read_csv(RESULTS_CSV)
        df_res.columns = df_res.columns.str.strip()
        ultima = df_res.iloc[-1]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Épocas", int(ultima["epoch"]))
        k2.metric("Precision", f"{ultima['metrics/precision(B)'] * 100:.2f}%")
        k3.metric("Recall", f"{ultima['metrics/recall(B)'] * 100:.2f}%")
        k4.metric("mAP@50", f"{ultima['metrics/mAP50(B)'] * 100:.2f}%")
        k5.metric("mAP@50-95", f"{ultima['metrics/mAP50-95(B)'] * 100:.2f}%")

        st.divider()
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Evolución de métricas (Precision, Recall, mAP)**")
            st.line_chart(
                df_res.set_index("epoch")[
                    ["metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"]
                ]
            )
        with g2:
            st.markdown("**Pérdidas de entrenamiento vs. validación (Box y Cls)**")
            st.line_chart(
                df_res.set_index("epoch")[
                    ["train/box_loss", "val/box_loss", "train/cls_loss", "val/cls_loss"]
                ]
            )
    else:
        st.warning(f"No se encontró '{RESULTS_CSV}'.")

    if os.path.exists(RESULTS_PNG):
        with st.expander("Ver imagen original results.png"):
            st.image(RESULTS_PNG, use_container_width=True)