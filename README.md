# EdgeIA_Vision: YOLOv8 & OpenCV Bin Picking System for KUKA Robots

## Summary / Resumen

- **English**: Overview of the project architecture, YOLOv8 training performance (99.96% mAP50), and OpenCV scripts for 180° pose disambiguation and KUKA EKI communication.
- **Español**: Resumen de la arquitectura del proyecto, métricas del entrenamiento de YOLOv8 (99.96% mAP50) y scripts de OpenCV para la corrección de pose a 180° y comunicación KUKA EKI.

---

# English Version

## 1. Project Overview & Progress
**EdgeIA_Vision** is an industrial computer vision and deep learning solution developed for automated metallic component de-stacking (**Random Bin Picking**) using a **KUKA KRC4** industrial robot controller. 

The pipeline addresses real-world industrial challenges observed in bin picking trials (such as metallic glare, bin shadows, part overlap, and 180° gripper orientation flips caused by asymmetric hole distributions) through a two-stage computer vision architecture:
1. **Object Detection & Localization**: Real-time identification of metallic parts in dense containers using a custom-trained **YOLOv8** model.
2. **Geometric ROI Analysis & Pose Correction**: High-resolution contour analysis using OpenCV to locate exact pick coordinates, resolve 180° orientation ambiguity based on hole asymmetry, and format coordinate payloads for KUKA EthernetKRL (EKI).

---

## 2. YOLOv8 Model Performance Metrics
The YOLOv8 model was trained over **50 epochs** on the metallic workpiece dataset (`Workpiece detection.v1i.yolov8`). The final validation metrics demonstrate high accuracy and reliability for robotic guidance:

| Metric | Final Value (Epoch 50) | Industrial & Technical Significance |
|---|---|---|
| **mAP50** | **99.96%** (`0.99957`) | Near-perfect object detection and classification accuracy across the bin. |
| **mAP50-95** | **94.92%** (`0.94921`) | High-precision bounding box alignment required for tight ROI cropping. |
| **Precision** | **100.0%** (`1.00000`) | Zero false positives; immune to metallic reflections and bin background artifacts. |
| **Recall** | **99.28%** (`0.99279`) | Full component detection rate in dense, overlapping bin configurations. |

---

## 3. Developed Scripts & Architecture

### A. `train_piezas.py` — Neural Network Training
Trains the YOLOv8 model for 50 epochs and exports the optimal neural network weights (`best.pt`).

### B. `probar_yolo.py` — Inference & ROI Extraction
Performs detection on container images using `best.pt`, plots predictions, and crops individual component Region of Interest (ROI) images (`pieza_recortada_X.jpg`).

### C. `calcular_pick_point.py` — Pick Point & 180° Orientation Disambiguation
- **Preprocessing**: Applies 2x upscaling and Contrast Limited Adaptive Histogram Equalization (CLAHE) with Gaussian Adaptive Thresholding to eliminate lighting shadows.
- **Centroid & Angle**: Extracts the outer parent contour (`parent_idx == -1`) to calculate the geometric center $(X, Y)$ and main orientation angle $A$.
- **180° Asymmetry Rule**: Evaluates the position of the largest internal hole (`parent_idx != -1`) relative to the centroid $cx$. If the hole is located to the left of the centroid, the algorithm adds $180^\circ$ to the angle $A$, resolving the pose inversion issue documented in field tests.
- **KUKA EKI Communication**: Formats the 6D posture into a socket string (`X, Y, Z, A, B, C\r\n`) with the mandatory KUKA line terminator (`EOS="13,10"`).

---
---

# Versión en Español

## 1. Resumen del Proyecto y Avances
**EdgeIA_Vision** es una solución industrial de visión por computadora y aprendizaje profundo desarrollada para la automatización del desapilado de componentes metálicos (**Random Bin Picking**) mediante un robot industrial **KUKA KRC4**.

El sistema resuelve desafíos físicos reales observados en ensayos de campo (reflejos metálicos, sombras dentro del contenedor, solapamiento de piezas e inversiones de pose de la garra a 180° por distribución asimétrica de orificios) mediante una arquitectura de visión en dos etapas:
1. **Detección y Localización de Objetos**: Identificación en tiempo real de piezas metálicas en contenedores amontonados mediante un modelo **YOLOv8** entrenado a medida.
2. **Análisis Geométrico ROI y Corrección de Pose**: Análisis de contornos en alta resolución con OpenCV para obtener coordenadas exactas de agarre, resolver la ambigüedad de orientación a 180° según la asimetría de orificios y formatear las tramas de comunicación para KUKA EthernetKRL (EKI).

---

## 2. Métricas Principales del Modelo YOLOv8
El modelo YOLOv8 fue entrenado durante **50 épocas** sobre el conjunto de datos de piezas metálicas (`Workpiece detection.v1i.yolov8`). Las métricas finales de validación demuestran un rendimiento óptimo para guiado robótico:

| Métrica | Valor Final (Época 50) | Significado Técnico e Industrial |
|---|---|---|
| **mAP50** | **99.96%** (`0.99957`) | Exactitud de detección y clasificación prácticamente perfecta en toda la bandeja. |
| **mAP50-95** | **94.92%** (`0.94921`) | Ajuste de cajas delimitadoras con precisión milimétrica para recortes ROI limpios. |
| **Precision** | **100.0%** (`1.00000`) | Ausencia total de falsos positivos frente a reflejos metálicos y bordes del contenedor. |
| **Recall** | **99.28%** (`0.99279`) | Cobertura completa de detección de piezas en configuraciones amontonadas. |

---

## 3. Scripts Desarrollados y Arquitectura

### A. `train_piezas.py` — Entrenamiento de la Red Neuronal
Entrena la red YOLOv8 durante 50 épocas y exporta los pesos óptimos del modelo (`best.pt`).

### B. `probar_yolo.py` — Inferencia y Extracción de ROI
Ejecuta la detección en imágenes de la bandeja utilizando `best.pt`, genera la imagen delimitada y recorta cada pieza individualmente (`pieza_recortada_X.jpg`).

### C. `calcular_pick_point.py` — Cálculo de Pick Point y Corrección a 180°
- **Preprocesamiento**: Aplica reescalado 2x y ecualización adaptativa de contraste (CLAHE) con umbralizado adaptativo gaussiano para aislar orificios bajo sombras.
- **Centroide y Ángulo Base**: Analiza el contorno padre exterior (`parent_idx == -1`) para calcular el centro geométrico $(X, Y)$ y el ángulo de inclinación principal $A$.
- **Regla de Asimetría a 180°**: Evalúa la posición del orificio interno principal (`parent_idx != -1`) respecto al centroide $cx$. Si el orificio queda a la izquierda del centro, el algoritmo suma $180^\circ$ al ángulo $A$, resolviendo de forma definitiva la falla de orientación registrada en ensayos previos.
- **Comunicación KUKA EKI**: Formatea la pose 6D en una cadena binaria (`X, Y, Z, A, B, C\r\n`) con el terminador de línea obligatorio para KUKA KRC4 (`EOS="13,10"`).
