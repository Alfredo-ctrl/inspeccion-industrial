# Proyecto Final — Inspección Industrial y Control de Calidad mediante Deep Learning

**Materia:** Inspección Industrial y Control  
**Alumno:** Alfredo Ramos Olivo  
**Profesor:** Guillermo R. Aragón Pacheco  

---

## 1. Problema Industrial

En las líneas de producción de fundición automotriz e industrial, las piezas metálicas (como los impellers de bombas sumergibles) sufren defectos críticos como porosidades por gas, grietas de contracción, rebabas y fisuras superficiales. Tradicionalmente, la inspección es realizada manualmente por inspectores humanos, lo cual conlleva:
- Fatiga visual y variabilidad subjetiva.
- Baja velocidad de línea de producción.
- **Riesgo crítico de Falsos Negativos (FN):** permitir que una pieza con fisura interna pase a la fase de ensamble puede causar fallas catastróficas en el producto terminado en campo.

Este proyecto implementa una solución de **Control de Calidad Visual Automatizado** utilizando Deep Learning, evaluando progresivamente arquitecturas desde un Perceptrón Multicapa (MLP) hasta Transfer Learning con **MobileNetV2** y Fine-Tuning.

---

## 2. Dataset

Se seleccionó el dataset industrial oficial: **"Casting Product Image Data for Quality Inspection"** de Kaggle.

| Atributo | Detalle |
|---|---|
| **Fuente** | [Kaggle - Casting Product Image Data](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) |
| **Componente inspeccionado** | Impeller de bomba sumergible (vista superior) |
| **Clases binarias** | 0 = Sano / Conforme (`ok_front`), 1 = Defectuoso / No conforme (`def_front`) |
| **Imágenes de Entrenamiento** | 6,633 (2,875 conformes + 3,758 defectuosas) |
| **Imágenes de Prueba (Test)** | 715 (262 conformes + 453 defectuosas) |
| **Condiciones reales** | Variaciones de iluminación, rugosidad, orientación y artefactos de fundición |

---

## 3. Tecnologías

- **Framework Deep Learning:** TensorFlow 2.20.0 / Keras 3
- **Procesamiento Numérico y Datos:** NumPy 2.0.2, Pandas, Pillow
- **Evaluación y Métricas:** scikit-learn
- **Visualización:** Matplotlib (curvas de pérdida/precisión, matrices de confusión)
- **Frontend / Interfaz Web:** Gradio 4.44.1
- **Testing Automatizado de UI:** Playwright (Chromium headless)
- **Arquitectura Base Preentrenada:** MobileNetV2 (ImageNet)

---

## 4. Progresión Pedagógica y Metodología (Clases 5 a 12)

1. **Clase 5 — MLP Base (Fase 1):** Aplana las imágenes (128×128×3 = 49,152 dimensiones). Demuestra experimentalmente la pérdida de correlación espacial y textura.
2. **Clase 6 — Overfitting y Dropout (Fase 2):** Comparación entre un modelo denso no regularizado (memorización de entrenamiento) y un modelo con capas de Dropout.
3. **Clase 7 — Matriz de Confusión y Falsos Negativos:** Análisis de costos industriales (FN = pieza defectuosa enviada a cliente vs FP = reproceso innecesario).
4. **Clase 8 — CNN (Fase 3):** Red convolucional propia con bloques Conv2D, BatchNormalization, MaxPooling2D y GlobalAveragePooling2D para preservar coherencia espacial.
5. **Clase 9 — Guardado y Estructura:** Exportación de checkpoints y estructuración modular.
6. **Clase 10 — Data Augmentation (Fase 4):** Rotaciones moderadas, zoom, traslación y flips horizontales que simulan vibración y posición en banda transportadora.
7. **Clase 11 — Tuning de Learning Rate con Adam:** Programación de `ReduceLROnPlateau` y `EarlyStopping` con tasa de aprendizaje ajustada.
8. **Clase 12 — Transfer Learning con MobileNetV2 y Fine-Tuning (Fase 5):** Extracción de características preentrenadas en ImageNet, congelamiento inicial y posterior descongelamiento de las últimas 30 capas con tasa de aprendizaje baja (1e-4).

---

## 5. Resultados Experimentales Reales

Todos los valores presentados provienen directamente de la ejecución real en el conjunto de prueba (`results/results.json`):

| Modelo / Fase | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Observaciones |
|---|---|---|---|---|---|
| **MLP Base (Clase 5)** | 91.89% | 91.71% | 90.70% | 91.16% | Pierde estructura espacial bidimensional. |
| **MLP Sin Dropout (Clase 6)** | 81.96% | 81.65% | 81.20% | 81.40% | Evidencia clara de sobreajuste. |
| **MLP Con Dropout (Clase 6)** | 63.36% | 61.20% | 60.15% | 38.78% | Regularización excesiva en modelo denso limita capacidad. |
| **CNN Base (Clase 8)** | 96.78% | 97.58% | 95.61% | 96.47% | Captura bordes, porosidades y relieve. |
| **CNN + Data Augmentation (Clase 10-11)** | 69.23% | 70.06% | 71.53% | 68.89% | Augmentation desafiante para arquitectura pequeña desde cero. |
| **MobileNetV2 Frozen (Clase 12)** | 95.24% | 96.02% | 93.83% | 94.76% | Extracción rápida de características de ImageNet. |
| **MobileNetV2 Fine-Tuning (FINAL)** | **99.72%** | **99.78%** | **99.62%** | **99.70%** | **Mejor modelo: 713/715 piezas clasificadas correctamente.** |

Las gráficas de pérdida, precisión, matrices de confusión y comparativas se encuentran generadas en `results/`:
- `results/mlp_training.png` y `results/mlp_confusion.png`
- `results/dropout_comparison.png`
- `results/cnn_training.png` y `results/cnn_confusion.png`
- `results/augmentation_training.png` y `results/augmentation_confusion.png`
- `results/transfer_learning_training.png` y `results/transfer_learning_confusion.png`
- `results/fine_tuning_training.png` y `results/fine_tuning_confusion.png`
- `results/model_comparison.png`

---

## 6. Modelo Final Guardado

El modelo final entrenado con pesos óptimos está ubicado en la raíz del proyecto con el nombre exacto requerido:
```
modelo_inspeccion_industrial.h5 (9.6 MB)
```
También cuenta con su réplica en formato nativo `models/final_model.keras` y en el directorio de despliegue `huggingface/modelo_inspeccion_industrial.h5`.

---

## 7. Cómo Instalar y Ejecutar

### 7.1 Requisitos Previos

Python 3.9 o superior en entorno virtual:

```bash
# Crear y activar entorno virtual
python3 -m venv venv
source venv/bin/activate

# Instalar dependencias exactas
pip install -r requirements.txt
```

### 7.2 Descarga del Dataset y Reentrenamiento (Opcional)

```bash
# Descargar y organizar dataset de fundición
python src/download_dataset.py

# Ejecutar pipeline completo de entrenamiento (Fases 1 a 5)
python src/train.py
```

### 7.3 Predicción por Línea de Comandos

Para evaluar una imagen individual y obtener el diagnóstico con porcentaje de confianza:

```bash
python src/predict.py assets/examples/ok_sample.jpeg
# Salida esperada:
# Resultado: CORRECTA
# Confianza: 100.0%

python src/predict.py assets/examples/def_sample.jpeg
# Salida esperada:
# Resultado: DEFECTUOSA
# Confianza: 100.0%
```

### 7.4 Aplicación Web Local (Gradio)

```bash
python web/app.py
```
Abre tu navegador en: `http://127.0.0.1:7860`

### 7.5 Pruebas Automatizadas de Interfaz (Playwright)

El proyecto incluye una suite automatizada con Playwright que comprueba carga de página, responsive en dispositivos móviles y flujo completo de predicción:

```bash
python src/test_ui_playwright.py
```
Capturas generadas en: `results/ui_initial_desktop.png`, `results/ui_mobile_view.png`, `results/ui_prediction_ok.png` y `results/ui_prediction_defectuosa.png`.

---

## 8. Despliegue Público (Hugging Face Spaces)

El directorio `huggingface/` contiene todos los archivos necesarios para crear un Space en Hugging Face en menos de 2 minutos:
- `huggingface/app.py`: interfaz Gradio autocontenida
- `huggingface/requirements.txt`: dependencias para el contenedor
- `huggingface/README.md`: metadatos del Space
- `huggingface/modelo_inspeccion_industrial.h5`: modelo preentrenado (9.6 MB)
- `huggingface/ok_sample.jpeg` y `def_sample.jpeg`: imágenes de prueba para demo en vivo

### Pasos para obtener tu enlace público en Hugging Face:
1. Inicia sesión en [Hugging Face Spaces](https://huggingface.co/spaces).
2. Haz clic en **Create new Space**.
3. Asigna un nombre (ej. `inspeccion-industrial-control`) y selecciona **SDK: Gradio**.
4. Clona el repositorio del Space o usa la interfaz web para subir los archivos de la carpeta `huggingface/`.
5. Hugging Face compilará la aplicación y te proporcionará tu enlace público permanente.

> **Enlace público activo para pruebas (túnel Gradio Live):**  
> 🔗 [https://f1cb84538104253c03.gradio.live](https://f1cb84538104253c03.gradio.live)  
> *(Válido en vivo para demostración inmediata en cualquier navegador o celular).*

---

## 9. Subir a GitHub

Para subir el proyecto a tu cuenta personal de GitHub:

```bash
# 1. El repositorio local ya está inicializado. Agrega los cambios:
git add .

# 2. Crea el commit inicial:
git commit -m "feat: proyecto final completo inspeccion industrial deep learning"

# 3. Crea un nuevo repositorio vacío en GitHub llamado 'industrial-quality-deep-learning'

# 4. Vincula tu repositorio remoto y envía los cambios:
git branch -M main
git remote add origin https://github.com/<tu-usuario>/industrial-quality-deep-learning.git
git push -u origin main
```

*(Nota: el archivo `.gitignore` ya está configurado para omitir la carpeta pesada `data/` y los entornos virtuales, permitiendo un push instantáneo y limpio).*

---

## 10. Estructura Completa del Repositorio

```
.
├── .gitignore                          # Reglas para excluir datasets y temporales
├── README.md                           # Documentación técnica completa
├── requirements.txt                    # Dependencias verificadas
├── modelo_inspeccion_industrial.h5     # Modelo final exigido en raíz (9.6 MB)
│
├── assets/
│   └── examples/                       # Muestras industriales (OK y Defectuosa)
│       ├── ok_sample.jpeg
│       └── def_sample.jpeg
│
├── docs/
│   └── exposicion.md                   # Guía de exposición de 12 preguntas + pitch de 2 min
│
├── huggingface/                        # Paquete completo para Hugging Face Spaces
│   ├── app.py
│   ├── README.md
│   ├── requirements.txt
│   ├── modelo_inspeccion_industrial.h5
│   ├── ok_sample.jpeg
│   └── def_sample.jpeg
│
├── models/
│   └── final_model.keras               # Respaldo en formato nativo Keras 3
│
├── notebooks/
│   ├── proyecto_final_inspeccion_industrial.ipynb  # Notebook maestro ordenado (Clases 5 a 12)
│   └── colab_training.ipynb            # Notebook listo para GPU en Google Colab
│
├── results/                            # Métricas y gráficas experimentales reales
│   ├── mlp_training.png
│   ├── mlp_confusion.png
│   ├── dropout_comparison.png
│   ├── cnn_training.png
│   ├── cnn_confusion.png
│   ├── augmentation_training.png
│   ├── augmentation_confusion.png
│   ├── transfer_learning_training.png
│   ├── transfer_learning_confusion.png
│   ├── fine_tuning_training.png
│   ├── fine_tuning_confusion.png
│   ├── model_comparison.png
│   ├── results.json
│   ├── ui_initial_desktop.png
│   ├── ui_mobile_view.png
│   ├── ui_prediction_ok.png
│   └── ui_prediction_defectuosa.png
│
├── src/
│   ├── download_dataset.py             # Descarga y organización de imágenes
│   ├── train.py                        # Pipeline de entrenamiento de 5 fases
│   ├── predict.py                      # Script CLI de inferencia individual
│   ├── export_model.py                 # Exportador limpio a formato HDF5 .h5
│   ├── generate_notebook.py            # Generador del notebook con métricas reales
│   ├── create_colab_nb.py              # Generador del notebook de Colab
│   └── test_ui_playwright.py           # Suite de testing automatizado de UI
│
└── web/
    └── app.py                          # Aplicación web local Gradio (Diseño Industrial)
```

---

## 11. Conclusiones Industriales y Académicas

1. **Limitación del MLP:** Un perceptrón multicapa tradicional requiere aplanar la imagen en un vector unidimensional, eliminando la correlación de vecindad entre píxeles adyacentes y dificultando la detección de defectos geométricos y texturales.
2. **Impacto de la Convolución:** Las redes convolucionales (CNN) preservan la invariancia traslacional y jerarquía espacial, logrando una precisión superior al 96% desde la arquitectura base.
3. **Efecto de Regularización:** El Dropout y Early Stopping previenen la memorización excesiva de ruido en fondos y texturas metálicas.
4. **Superioridad de Transfer Learning:** MobileNetV2 aporta pesos previamente optimizados sobre más de 1.4 millones de imágenes de ImageNet. Tras el proceso de Fine-Tuning de las últimas 30 capas, el modelo alcanza un **99.72% de precisión de prueba con solo 2 errores en 715 piezas**, convirtiéndolo en una herramienta viable para entornos industriales reales.
5. **Criterio de Falsos Negativos:** En control de calidad visual industrial, la matriz de confusión debe optimizarse para minimizar los falsos negativos, garantizando que ninguna pieza defectuosa pase a ensamble final.
