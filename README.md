<p align="center">
  <img src="assets/banner.svg" alt="Industrial Casting Defect Inspection via Deep Learning" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/FRAMEWORK-TENSORFLOW%202.20%20%2F%20KERAS%203-0F172A?style=flat-square&labelColor=060911&color=1E293B" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/BACKBONE-MOBILENETV2-0F172A?style=flat-square&labelColor=060911&color=1E293B" alt="MobileNetV2" />
  <img src="https://img.shields.io/badge/TEST%20ACCURACY-99.72%25-0F172A?style=flat-square&labelColor=060911&color=0284C7" alt="Accuracy" />
  <img src="https://img.shields.io/badge/DEFECT%20RECALL-99.62%25-0F172A?style=flat-square&labelColor=060911&color=10B981" alt="Recall" />
</p>

---

## 1. Problema Industrial

En las líneas de producción de fundición automotriz e industrial, las piezas metálicas (como los impellers de bombas sumergibles) sufren defectos críticos como porosidades por gas, grietas de contracción, rebabas y fisuras superficiales. Tradicionalmente, la inspección es realizada manualmente por inspectores humanos, lo cual conlleva:
- Fatiga visual y variabilidad subjetiva.
- Baja velocidad en línea de producción.
- **Riesgo crítico de Falsos Negativos (FN):** permitir que una pieza con fisura interna pase a la fase de ensamble puede causar fallas estructurales en el producto terminado en campo.

Este sistema implementa una arquitectura de **Control de Calidad Visual Automatizado** utilizando Deep Learning, evaluando progresivamente arquitecturas desde un Perceptrón Multicapa (MLP) hasta Transfer Learning con **MobileNetV2** y Fine-Tuning.

---

## 2. Dataset

Se utilizó el corpus industrial **"Casting Product Image Data for Quality Inspection"** (Kaggle):

| Atributo | Especificación |
| :--- | :--- |
| **Fuente** | [Kaggle - Casting Product Image Data](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) |
| **Componente inspeccionado** | Impeller de bomba sumergible (vista superior) |
| **Clases binarias** | `0` = Conforme (`ok_front`), `1` = Defectuoso (`def_front`) |
| **Imágenes de Entrenamiento** | `6,633` (`2,875` conformes + `3,758` defectuosas) |
| **Imágenes de Prueba (Test)** | `715` (`262` conformes + `453` defectuosas) |
| **Condiciones operativas** | Variaciones de iluminación, rugosidad, orientación y artefactos de fundición |

---

## 3. Stack Tecnológico

- **Framework Deep Learning:** TensorFlow 2.20.0 / Keras 3
- **Arquitectura Preentrenada:** MobileNetV2 (ImageNet)
- **Procesamiento Numérico:** NumPy 2.0.2, Pandas, Pillow
- **Evaluación y Métricas:** scikit-learn
- **Visualización:** Matplotlib (curvas de pérdida/precisión, matrices de confusión)
- **Interfaces de Inferencia:** Streamlit Cloud & Gradio 4.44.1
- **Testing Automatizado de UI:** Playwright (Chromium headless)

---

## 4. Metodología Experimental

1. **Fase 1 — MLP Base:** Aplanamiento de imágenes (`128x128x3 = 49,152` dimensiones) para demostrar experimentalmente la pérdida de correlación espacial y textura.
2. **Fase 2 — Análisis de Overfitting y Regularización:** Comparación entre un modelo denso no regularizado y regularización mediante Dropout.
3. **Fase 3 — Red Convolucional Propia (CNN):** Bloques `Conv2D`, `BatchNormalization`, `MaxPooling2D` y `GlobalAveragePooling2D` para preservar coherencia espacial e invariancia traslacional.
4. **Fase 4 — Data Augmentation & Planificación de Learning Rate:** Rotaciones moderadas, zoom, traslación, flips horizontales y programación con `ReduceLROnPlateau` + `EarlyStopping`.
5. **Fase 5 — Transfer Learning con MobileNetV2 y Fine-Tuning:** Extracción de características preentrenadas en ImageNet, congelamiento inicial del backbone y posterior descongelamiento selectivo de las últimas 30 capas con tasa de aprendizaje reducida (`1e-4`).

---

## 5. Resultados Experimentales

Métricas obtenidas sobre el conjunto de prueba independiente (`N = 715`, registradas en `results/results.json`):

| Arquitectura / Configuración | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Observaciones Técnicas |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **MLP Base** | 91.89% | 91.71% | 90.70% | 91.16% | Pierde estructura espacial bidimensional. |
| **MLP Sin Dropout** | 81.96% | 81.65% | 81.20% | 81.40% | Evidencia de sobreajuste en entrenamiento. |
| **MLP Con Dropout** | 63.36% | 61.20% | 60.15% | 38.78% | Regularización excesiva en arquitectura densa. |
| **CNN Propia (3 Bloques)** | 96.78% | 97.58% | 95.61% | 96.47% | Captura bordes, porosidades y relieve metálico. |
| **CNN + Data Augmentation** | 69.23% | 70.06% | 71.53% | 68.89% | Perturbaciones geométricas sobre red pequeña desde cero. |
| **MobileNetV2 (Frozen Backbone)** | 95.24% | 96.02% | 93.83% | 94.76% | Extracción directa de características de ImageNet. |
| **MobileNetV2 (Fine-Tuned)** | **99.72%** | **99.78%** | **99.62%** | **99.70%** | **713 de 715 piezas clasificadas correctamente.** |

### Comparativa General de Arquitecturas
<p align="center">
  <img src="results/model_comparison.png" alt="Model Comparison" width="90%" />
</p>

### Curvas de Entrenamiento y Matriz de Confusión (MobileNetV2 Fine-Tuned)
<p align="center">
  <img src="results/fine_tuning_training.png" alt="Fine-Tuning Training Curves" width="58%" />
  <img src="results/fine_tuning_confusion.png" alt="Fine-Tuning Confusion Matrix" width="38%" />
</p>

### Interfaz de Inspección en Producción
<p align="center">
  <img src="results/ui_prediction_ok.png" alt="Inspection UI OK" width="48%" />
  <img src="results/ui_prediction_defectuosa.png" alt="Inspection UI Defect" width="48%" />
</p>

---

## 6. Estructura del Repositorio

```text
inspeccion-industrial/
├── assets/
│   ├── banner.svg                      # Banner arquitectónico vectorial
│   └── examples/                       # Muestras industriales (OK y Defectuosa)
├── docs/
│   └── exposicion.md                   # Documentación técnica complementaria
├── models/
│   └── final_model.keras               # Respaldo del modelo en formato nativo Keras 3
├── notebooks/
│   ├── proyecto_final_inspeccion_industrial.ipynb
│   └── colab_training.ipynb
├── results/                            # Gráficas de entrenamiento, matrices de confusión y JSON
├── src/
│   ├── download_dataset.py             # Descarga y estructuración del dataset
│   ├── train.py                        # Pipeline de entrenamiento de 5 fases
│   ├── predict.py                      # Inferencia individual por CLI
│   ├── export_model.py                 # Exportación a formato HDF5 (.h5)
│   └── test_ui_playwright.py           # Suite de pruebas automatizadas con Playwright
├── web/
│   └── app.py                          # Interfaz web Gradio
├── streamlit_app.py                    # Aplicación principal para Streamlit Cloud
├── modelo_inspeccion_industrial.h5     # Pesos entrenados del modelo final (9.6 MB)
├── requirements.txt                    # Dependencias de producción
└── README.md                           # Especificación técnica del sistema
```

---

## 7. Instalación y Ejecución

### Entorno Local y CLI
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Inferencia por línea de comandos
python src/predict.py assets/examples/ok_sample.jpeg
python src/predict.py assets/examples/def_sample.jpeg
```

### Interfaz Web Interactiva
```bash
# Ejecutar con Streamlit
streamlit run streamlit_app.py

# O ejecutar con Gradio
python web/app.py
```

---

## 8. Conclusiones de Ingeniería

1. **Limitación Estructural del MLP:** El aplanamiento vectorial destruye la topología bidimensional de la imagen, impidiendo aislar micro-fisuras o porosidades locales.
2. **Jerarquía Espacial Convolucional:** Los filtros convolucionales capturan gradientes locales y texturas superficiales, elevando la exactitud por encima del `96.7%`.
3. **Transfer Learning y Fine-Tuning:** El ajuste fino de las últimas 30 capas de MobileNetV2 adapta los detectores de bordes de ImageNet a la morfología específica de fundición metálica, alcanzando **`99.72%` de exactitud y `99.62%` de recall**, minimizando el riesgo de falsos negativos en línea de ensamble.

---

## Autor

**Alfredo Ramos**  
Artificial Intelligence & Computer Vision Engineer  
[GitHub](https://github.com/Alfredo-ctrl) · [LinkedIn](https://linkedin.com/in/alfredo-ramos-olivan-07751a3a5)
