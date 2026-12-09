# EdgeIA_Vision — Modular Open-Source 2D Bin Picking & KUKA EKI Bridge

[🇺🇸 English](#english-version) | [🇦🇷 Español](#versión-en-español)

---

<a name="english-version"></a>
## 🇺🇸 English Version

### 1. Why this project exists (Industrial Problem, Open-Source Lab)
**EdgeIA_Vision** is an experimental, modular computer vision pipeline built in an industrial automation environment using an **open-source stack** (Python, YOLOv8, OpenCV, ONNX Runtime, Streamlit, and Docker).

It was born out of real **Random Bin Picking** trials with metallic workpieces and a **KUKA KRC4** robot controller. During physical cell testing, three recurring bottlenecks showed up:
1. **Metallic glare and shadows** inside plastic bins that broke standard thresholding.
2. **180° gripper orientation flips** caused by asymmetric holes on the workpiece that template-matching algorithms misread.
3. **High-friction proprietary integration:** getting a closed 3D vision suite to talk to KUKA Ethernet KRL (EKI) required low-level packet debugging with Wireshark, custom buffer resizing, and explicit `\r\n` (`EOS="13,10"`) line terminators.

Instead of treating vision as a black box, this project explores how far an open-source, modular 2D pipeline can go—from raw camera frames to **millimeter `BASE` coordinates** sent over a **TCP/IP socket**—while keeping every stage inspectable, tunable, and easy to test offline.

---

### 2. How the Project Evolved Modularly

Each module was added to solve a concrete bottleneck discovered during testing:

#### Stage 1 — Detection & ROI Cropping (`2_probar_yolo.py`)
* **Problem:** Detecting overlapping metallic parts inside a bin without false positives from bin walls or specular reflections.
* **Solution:** Trained a custom **YOLOv8** detector for **50 epochs** on `Workpiece-detection-1`. The script runs inference with `best.pt`, plots bounding boxes, and crops each detected part into an individual Region of Interest (ROI) for downstream geometry checks.
* **Validation Metrics (Epoch 50):**
  * **mAP@50:** `99.96%` (`0.99957`)
  * **mAP@50-95:** `94.92%` (`0.94921`)
  * **Precision:** `100.0%` (`1.00000`)
  * **Recall:** `99.28%` (`0.99279`)

#### Stage 2 — Geometric Inspection & 180° Disambiguation (`medir_pieza.py`)
* **Problem:** A bounding box alone doesn't tell the gripper *where* to pick or *which way* the asymmetric part is facing.
* **Solution:** Built a two-step OpenCV contour pipeline on each YOLO crop:
  * **Preprocessing:** `3x` bicubic upscaling + `15 px` border padding, grayscale conversion, **CLAHE** (`clipLimit=3.5`), Gaussian blur, and dual thresholding (70% of Otsu + morphology for the outer part; Gaussian adaptive thresholding for internal holes).
  * **Step 1 (Part Isolation):** Filters outer contours (`parent_idx == -1`) by area, extent, and aspect ratio to compute the part centroid `(cx_p, cy_p)`.
  * **Step 2 (Asymmetric Hole Vector):** Inspects direct child contours (`parent_idx == idx_pieza`) to locate the oblong hole `(cx_o, cy_o)`. The vector from centroid to oblong hole (`atan2(dy, dx)`) locks the exact orientation (`Rz`) and eliminates 180° flips.

#### Stage 3 — Edge Inference Optimization (`exportar_onnx.py`)
* **Problem:** Running PyTorch models directly on industrial CPUs/edge nodes adds unnecessary overhead.
* **Solution:** Exported `best.pt` to **ONNX** (`best.onnx`) so inference latency can be benchmarked side by side against PyTorch on CPU.

#### Stage 4 — Coordinate Transform & KUKA EKI Socket (`kuka_bridge.py` + `kuka_simulador.py`)
* **Problem:** Vision outputs local crop pixels, while the robot needs `BASE` coordinates in millimeters over TCP/IP—and testing on a physical KRC4 cell every time is slow.
* **Solution:**
  * `kuka_bridge.py` maps global `(u, v)` pixels and `Rz` into KUKA `BASE` poses (`X, Y, Z, A, B, C` in mm) and formats the TCP payload with the mandatory `\r\n` (`EOS="13,10"`) terminator.
  * `kuka_simulador.py` acts as a local TCP server (`127.0.0.1:54601`) that receives payloads and returns `ACK`, allowing full end-to-end testing without physical hardware.

#### Stage 5 — Unified Dashboard & Containerization (`5_app.py` + `Dockerfile` + `Makefile`)
* **Problem:** Running separate CLI scripts made parameter tuning slow, and `onnxruntime` had compatibility issues on local Windows Python environments.
* **Solution:**
  * Unified the entire workflow into a **Streamlit** app (`5_app.py`): live image/dataset inspection, `.pt` vs `.onnx` latency comparison, interactive OpenCV filter sliders, mm conversion, training metrics tab, and one-click TCP dispatch to the KUKA simulator.
  * Containerized the stack with **Docker** (`python:3.11-slim`, `onnxruntime`, `opencv-python-headless`) and a `Makefile` for reproducible execution.

---

### 3. Repository Structure

| File | Module / Role |
| :--- | :--- |
| `2_probar_yolo.py` | YOLOv8 inference (`best.pt`) and ROI cropping |
| `medir_pieza.py` | Batch OpenCV geometric validation (`OK` / `NOK`) and 180° pose logic |
| `exportar_onnx.py` | Exports `best.pt` to `best.onnx` |
| `kuka_bridge.py` | Pixel-to-mm (`BASE`) transform and KUKA EKI TCP/IP client (`\r\n`) |
| `kuka_simulador.py` | Local TCP/IP KUKA EKI simulator (`127.0.0.1:54601`) |
| `5_app.py` | Unified Streamlit dashboard (`.pt` vs `.onnx`, filters, mm, socket) |
| `requirements.txt` | Python dependencies (`ultralytics`, `onnxruntime`, `streamlit`, etc.) |
| `Dockerfile` / `.dockerignore` / `Makefile` | Reproducible Linux container setup |

---

### 4. How to Run

#### Option A: Docker (Recommended — runs both `.pt` and `.onnx`)
1. Start the KUKA TCP simulator on your host machine:
   ```bash
   python kuka_simulador.py
   ```
2. Build and run the container:
   ```bash
   make build
   make run
   ```
   *(Or directly: `docker build -t edgeia-vision .` and `docker run --rm -p 8501:8501 --add-host=host.docker.internal:host-gateway edgeia-vision`)*
3. Open **`http://localhost:8501`** in your browser.
4. To send poses from inside Docker to the simulator on your host, set **IP Robot / Simulador** in the sidebar to `host.docker.internal`.

#### Option B: Local Python
```bash
pip install -r requirements.txt
python kuka_simulador.py   # Terminal 1
streamlit run 5_app.py     # Terminal 2
```

---

### 5. What's Next (Phase 2 — Separate Repository)
To keep `EdgeIA_Vision` focused on 2D perception, edge inference, and TCP/IP integration, full 3D robotic simulation (**ROS 2 + Gazebo + MoveIt 2**) using the exported `best.onnx` model inside a ROS 2 perception node is planned as a separate robotics repository.

---
---

<a name="versión-en-español"></a>
## 🇦🇷 Versión en Español

### 1. De dónde sale este proyecto (Entorno industrial + stack open source)
**EdgeIA_Vision** es un proyecto experimental y modular de visión por computadora armado en un entorno industrial real, pero construido íntegramente con **tecnologías open source** (Python, YOLOv8, OpenCV, ONNX Runtime, Streamlit y Docker).

Nació a partir de ensayos reales de **Random Bin Picking** con piezas metálicas y un robot **KUKA KRC4**. En las pruebas de celda aparecieron tres problemas concretos que terminaron definiendo toda la arquitectura:
1. **Brillos metálicos y sombras** dentro del cajón plástico, que rompían los umbrales simples.
2. **Inversiones de orientación a 180°** en el agarre, porque los algoritmos de coincidencia de plantillas confundían los orificios asimétricos de la pieza.
3. **Fricción con software propietario:** hacer que una solución comercial cerrada se comunicara por sockets con **KUKA.Ethernet KRL (EKI)** implicó depurar tramas byte a byte con Wireshark, agrandar buffers y descubrir que KUKA exige el terminador `\r\n` (`EOS="13,10"`).

En lugar de quedarse con una caja negra comercial, este proyecto prueba qué tan lejos se puede llegar armando un pipeline propio, abierto y modular: desde la imagen cruda hasta las **coordenadas en milímetros (`BASE`)** enviadas por **socket TCP/IP**, pudiendo inspeccionar y ajustar cada etapa.

---

### 2. Evolución modular del proyecto

El sistema fue creciendo por etapas, agregando un módulo cada vez que surgía una necesidad práctica:

#### Etapa 1 — Detección y recorte de ROIs (`2_probar_yolo.py`)
* **Problema:** Ubicar piezas metálicas apiladas dentro del cajón sin generar falsos positivos por reflejos o bordes del contenedor.
* **Solución:** Se entrenó un modelo **YOLOv8** durante **50 épocas** sobre el dataset `Workpiece-detection-1`. Este script corre `best.pt`, dibuja las detecciones y recorta cada pieza por separado (ROI) para analizar su geometría.
* **Métricas finales (Época 50):**
  * **mAP@50:** `99.96%` (`0.99957`)
  * **mAP@50-95:** `94.92%` (`0.94921`)
  * **Precision:** `100.0%` (`1.00000`)
  * **Recall:** `99.28%` (`0.99279`)

#### Etapa 2 — Análisis geométrico y desambiguación a 180° (`medir_pieza.py`)
* **Problema:** La caja de YOLO ubica la pieza, pero no dice en qué punto exacto agarrar ni para qué lado está orientada.
* **Solución:** Se armó un pipeline de dos pasos en OpenCV sobre cada recorte:
  * **Preprocesamiento:** Reescalado bicúbico `3x` + borde de `15 px`, escala de grises, **CLAHE** (`clipLimit=3.5`), desenfoque gaussiano y doble umbralizado (70% de Otsu + morfología para la pieza externa; umbral adaptativo gaussiano para los orificios internos).
  * **Paso 1 (Aislar pieza):** Filtra contornos externos (`parent_idx == -1`) por área, *extent* y relación de aspecto para obtener el centroide de agarre `(cx_p, cy_p)`.
  * **Paso 2 (Vector al oblongo):** Busca los contornos hijos directos (`parent_idx == idx_pieza`) para ubicar el orificio oblongo asimétrico `(cx_o, cy_o)`. El vector desde el centroide hacia el oblongo (`atan2(dy, dx)`) fija el ángulo `Rz` sin ambigüedades y elimina los giros de 180°.

#### Etapa 3 — Optimización para Edge (`exportar_onnx.py`)
* **Problema:** Correr pesos de PyTorch directo en CPU industrial o dispositivos Edge suma latencia innecesaria.
* **Solución:** Se exportó `best.pt` a **ONNX** (`best.onnx`) para poder comparar tiempos de inferencia en CPU entre ambos formatos.

#### Etapa 4 — Conversión a milímetros y Socket KUKA EKI (`kuka_bridge.py` + `kuka_simulador.py`)
* **Problema:** La visión trabaja en píxeles locales del recorte, pero el robot necesita milímetros en su sistema `BASE` por TCP/IP —y depender de la celda física para cada prueba frena el desarrollo.
* **Solución:**
  * `kuka_bridge.py` transforma `(u, v)` globales y `Rz` a coordenadas `BASE` (`X, Y, Z, A, B, C` en mm) y arma la trama EKI con el cierre obligatorio `\r\n` (`EOS="13,10"`).
  * `kuka_simulador.py` levanta un servidor TCP/IP local (`127.0.0.1:54601`) que simula al controlador KUKA recibiendo poses y respondiendo `ACK`.

#### Etapa 5 — Tablero unificado y Docker (`5_app.py` + `Dockerfile` + `Makefile`)
* **Problema:** Ajustar parámetros en scripts sueltos era lento, y `onnxruntime` daba problemas de compatibilidad en el Python local de Windows.
* **Solución:**
  * Se unificó todo en **Streamlit** (`5_app.py`): inspección en vivo, comparación de latencia **`.pt` vs `.onnx`**, sliders para calibrar filtros de OpenCV, conversión a mm, pestaña con las métricas de entrenamiento y botón de envío por socket al simulador.
  * Se empaquetó todo con **Docker** (`python:3.11-slim`, `onnxruntime`, `opencv-python-headless`) y un `Makefile` para levantarlo de forma reproducible en cualquier máquina.

---

### 3. Estructura del Repositorio

| Archivo | Módulo / Función |
| :--- | :--- |
| `2_probar_yolo.py` | Inferencia con YOLOv8 (`best.pt`) y recorte de ROIs |
| `medir_pieza.py` | Validación geométrica en lote (`OK` / `NOK`) y cálculo de pose sin giro 180° |
| `exportar_onnx.py` | Exportación de `best.pt` a `best.onnx` |
| `kuka_bridge.py` | Conversión píxeles → mm (`BASE`) y cliente TCP/IP KUKA EKI (`\r\n`) |
| `kuka_simulador.py` | Simulador TCP/IP local del controlador KUKA (`127.0.0.1:54601`) |
| `5_app.py` | Tablero Streamlit unificado (`.pt` vs `.onnx`, filtros, mm y socket) |
| `requirements.txt` | Dependencias Python (`ultralytics`, `onnxruntime`, `streamlit`, etc.) |
| `Dockerfile` / `.dockerignore` / `Makefile` | Entorno contenerizado reproducible en Linux |

---

### 4. Cómo ejecutarlo

#### Opción A: Con Docker (Recomendado — corre `.pt` y `.onnx`)
1. Levantá el simulador del KUKA en tu PC:
   ```bash
   python kuka_simulador.py
   ```
2. Construí y corré el contenedor:
   ```bash
   make build
   make run
   ```
   *(O directamente: `docker build -t edgeia-vision .` y `docker run --rm -p 8501:8501 --add-host=host.docker.internal:host-gateway edgeia-vision`)*
3. Abrí **`http://localhost:8501`** en tu navegador.
4. Para enviar poses desde adentro de Docker al simulador en tu PC, poné `host.docker.internal` en el campo **IP Robot / Simulador** de la barra lateral.

#### Opción B: Python local
```bash
pip install -r requirements.txt
python kuka_simulador.py   # Terminal 1
streamlit run 5_app.py     # Terminal 2
```

---

### 5. Próxima etapa (Proyecto 2 aparte)
Para mantener `EdgeIA_Vision` enfocado en visión 2D, inferencia Edge e integración por sockets, la simulación física completa del brazo robótico (**ROS 2 + Gazebo + MoveIt 2**) usando `best.onnx` dentro de un nodo de percepción queda planteada como un segundo repositorio independiente de robótica.
