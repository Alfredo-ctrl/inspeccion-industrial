# Reporte de evaluación — inspeccion-industrial

**Estado: PENDIENTE DE EJECUCIÓN sobre el split de prueba.**
Este documento es el esqueleto del reporte reproducible. Las métricas del
modelo fine-tuned sobre las 715 imágenes de prueba **todavía no se han
medido en esta corrida independiente**: el dataset de prueba no se pudo
descargar el 28 de noviembre de 2026 (ver §1 y §8). Ninguna cifra de este reporte es inventada:
todos los valores de test aparecen como *pendiente de ejecución*, salvo la
prueba de humo del §6, que sí se corrió y se describe como lo que es.

- **Repo:** https://github.com/Alfredo-ctrl/inspeccion-industrial
- **Commit evaluado:** `36258a6` ("Remove hardcoded accuracy from Streamlit UI")
- **Fecha de este reporte:** 28 de noviembre de 2026
- **Modelo evaluado:** MobileNetV2 (ImageNet) + fine-tuning de las últimas
  30 capas, `models/final_model.keras` (también publicado como
  `modelo_inspeccion_industrial.h5`, mismo contenido funcional — ver §6)
- **Script de evaluación:** `src/evaluate.py` (en `src/` del repo)

---

## 1. Factibilidad — qué se encontró

| Pregunta | Respuesta |
|---|---|
| ¿El repo trae los pesos? | **Sí.** `models/final_model.keras` (23,828,530 bytes) y `modelo_inspeccion_industrial.h5` (10,056,336 bytes, md5 `035e2a0d71bb045779f9f7271655aa49`, idéntico al de `huggingface/`). No hace falta entrenar desde cero. |
| ¿El repo trae el dataset? | **No.** `data/` está en `.gitignore` y no viene en el clon. |
| ¿El script de descarga funciona? | **No, las dos URLs fallaron el 28 de noviembre de 2026.** `src/download_dataset.py` intenta primero `https://raw.githubusercontent.com/ravirajsinh45/manufacturing_defect_detection/master/casting_data.zip` → **404** (ese repositorio de GitHub ya no existe) y luego el bundle de Kaggle en Google Cloud Storage → **403** (requiere URL firmada / autenticación). |
| ¿Hay credenciales de Kaggle? | **No.** No existe `~/.kaggle` ni `kaggle.json` en esta máquina, y no hay datos de inspección en el workspace. |
| ¿Hay espejo público del dataset completo? | **No se encontró.** Se buscaron espejos en Hugging Face, GitHub y Roboflow. Lo único público es el subconjunto sin aumentar de 1,300 imágenes (512×512, `Kelompok200OK/dataset_defect_detection_200_OK`), que **no** es el split de 7,348 imágenes y no sirve como sustituto del test de 715. |
| ¿Se puede correr la evaluación hoy? | **No.** Falta el dataset de prueba. Todo lo demás está listo (pesos, entorno, script). |

**Conclusión de factibilidad:** la evaluación es factible y barata (inferencia
CPU de 715 imágenes, pocos minutos), pero está bloqueada por un solo
requisito: conseguir el dataset. Ver §8 para los pasos exactos.

## 2. Dataset y origen

- **Nombre:** "Casting Product Image Data for Quality Inspection"
- **Fuente:** https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product
- **Origen de las imágenes:** PILOT TECHNOCAST, Shapar, Rajkot (India).
  Impellers de bomba sumergible, vista superior, fotografiados con
  iluminación estable (Canon EOS 1300D). Licencia del dataset según Kaggle:
  CC BY-NC-ND 4.0.
- **Contenido:** 7,348 imágenes en escala de grises de 300×300 px, con
  aumentación ya aplicada por el autor, en dos clases:
  `def_front` (defectuosa) y `ok_front` (conforme). El dataset incluye además
  un segundo conjunto de 1,300 imágenes de 512×512 sin aumentar (519 ok,
  781 defectuosas), que **no** es el que usa este proyecto.
- **Split exacto (definido por el autor del dataset, no por este proyecto):**

  | Split | ok_front | def_front | Total |
  |---|---|---|---|
  | Train | 2,875 | 3,758 | 6,633 |
  | Test | 262 | 453 | 715 |
  | **Total** | **3,137** | **4,211** | **7,348** |

- **Cómo se dividió:** el autor del dataset publicó las carpetas `train/` y
  `test/` ya separadas. `src/download_dataset.py` las copia tal cual, sin
  remezclar. La validación se saca del train: `src/train.py` usa
  `validation_split=0.2` con `seed=42` sobre `data/train` (5,307 imágenes
  para entrenar, 1,326 para validar). El test no se toca durante el
  entrenamiento ni para elegir hiperparámetros.
- **Prevención de data leakage:** el split train/test es el del autor y se
  respeta sin modificar; la validación sale solo del train; el script de
  evaluación (`src/evaluate.py`) lee únicamente `data/test` y no usa
  ninguna imagen de train. No hay remezcla ni re-split en ningún paso.
- **Limitación conocida del dataset (honestidad):** el conjunto de 300×300
  trae aumentación ya aplicada y el autor hizo el split train/test después
  de aumentar. No hay metadatos que garanticen que variantes aumentadas de
  la misma pieza original no queden a ambos lados del split. Si eso ocurre,
  la exactitud en test puede estar algo inflada. No se puede verificar sin
  los metadatos originales; se deja constancia aquí en vez de ignorarlo.

## 3. Método de evaluación

- **Modelo:** el fine-tuned publicado en el repo (`models/final_model.keras`).
  Arquitectura: MobileNetV2 preentrenado en ImageNet, cabeza densa de 128
  unidades + dropout 0.3, salida sigmoide. Fine-tuning de las últimas 30
  capas con LR 1e-4 (ver `src/train.py`, fase 5).
- **Preprocesamiento (importante, fácil de equivocar):** imágenes a 128×128,
  RGB, píxeles 0–255 **sin** reescalar a 0–1. El grafo del modelo ya incluye
  `mobilenet_v2.preprocess_input` (así se entrenó y así lo hace
  `src/predict.py`). Reescalar a 0–1 antes de alimentar el modelo sería un
  error y daría métricas falsas.
- **Orden de clases:** alfabético, como `image_dataset_from_directory`:
  `def_front = 0`, `ok_front = 1`. Salida sigmoide > 0.5 ⇒ `ok_front`.
- **Umbral de decisión:** 0.5. Batch 32, sin shuffle en test.
- **Métricas:** exactitud, precisión, recall y F1 macro y por clase
  (scikit-learn), matriz de confusión 2×2. La clase positiva para el
  análisis de errores es `def_front`: un **falso negativo** es una pieza
  defectuosa clasificada como conforme (fila `def_front`, columna
  `ok_front`), el error crítico en línea de ensamble.
- **Entorno usado para la prueba de humo (§6):** Python 3.12.3,
  TensorFlow 2.21.0 (CPU), scikit-learn 1.9.1, NumPy 2.5.5, Pillow 13.0.0,
  Matplotlib 3.11.2, venv en `~/workspace/venvs/inspeccion-eval`.

## 4. Tabla de métricas por arquitectura — PENDIENTE DE EJECUCIÓN

La tabla se llenará corriendo `src/evaluate.py` para el modelo fine-tuned.
Las demás arquitecturas (MLP, CNN propia, transfer learning congelado)
requerirían reentrenar cada fase con `src/train.py`, porque el repo solo
publica los pesos del modelo final; sus cifras previas están en el
§5 como referencia no reproducida.

| Arquitectura / Configuración | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Estado |
|---|---|---|---|---|---|
| MLP Base | pendiente | pendiente | pendiente | pendiente | sin pesos publicados; requiere reentrenar fase 1 |
| MLP Sin Dropout | pendiente | pendiente | pendiente | pendiente | sin pesos publicados; requiere reentrenar fase 2 |
| MLP Con Dropout | pendiente | pendiente | pendiente | pendiente | sin pesos publicados; requiere reentrenar fase 2 |
| CNN Propia (3 Bloques) | pendiente | pendiente | pendiente | pendiente | sin pesos publicados; requiere reentrenar fase 3 |
| CNN + Data Augmentation | pendiente | pendiente | pendiente | pendiente | sin pesos publicados; requiere reentrenar fase 4 |
| MobileNetV2 (Frozen Backbone) | pendiente | pendiente | pendiente | pendiente | sin pesos publicados; requiere reentrenar fase 5a |
| **MobileNetV2 (Fine-Tuned)** | **pendiente** | **pendiente** | **pendiente** | **pendiente** | **pesos en el repo; bloqueado solo por el dataset** |

## 5. Valores publicados previamente en `results/results.json` (NO reproducidos)

El repo ya contiene estas cifras en `results/results.json`. Se copian aquí
**solo como referencia de lo que se afirmó antes**, no como resultado de
esta evaluación: no hay reporte enlazado que las respalde y este trabajo
existe precisamente para reproducirlas o corregirlas. No se deben volver a
publicar en el README hasta que la corrida independiente las confirme.

| Arquitectura | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| MLP Base | 0.9189 | 0.9171 | 0.9070 | 0.9116 |
| MLP Sin Dropout | 0.8196 | — | — | 0.8140 |
| MLP Con Dropout | 0.6336 | — | — | 0.3878 |
| CNN Propia | 0.9678 | 0.9758 | 0.9561 | 0.9647 |
| CNN + Data Augmentation | 0.6923 | 0.7006 | 0.7153 | 0.6889 |
| MobileNetV2 (Frozen) | 0.9524 | 0.9602 | 0.9383 | 0.9476 |
| MobileNetV2 (Fine-Tuned) | 0.9972 | 0.9978 | 0.9962 | 0.9970 |

Nota: los valores de fine-tuning (99.72% exactitud, 99.62% recall) son los
que se quitaron del README el 28 de noviembre de 2026 por falta de reporte.
Si la reproducción los confirma, vuelven al README con enlace a este
documento; si difieren, se publica lo medido, no lo anterior.

## 6. Prueba de humo — lo único medido hoy (28 nov 2026)

Para verificar que los pesos publicados funcionan, se cargaron ambos
archivos del modelo y se predijeron las 8 imágenes de ejemplo que trae el
propio repo en `assets/examples/`. Es una verificación de que el modelo
carga y el camino de inferencia funciona, **no** una evaluación: son 8
imágenes, casi seguro vistas durante el entrenamiento, y con 8 aciertos no
se puede estimar ninguna métrica de test.

| Archivo | Aciertos sobre 8 ejemplos |
|---|---|
| `modelo_inspeccion_industrial.h5` | 8/8 |
| `models/final_model.keras` | 8/8 |

Ambos archivos dan predicciones idénticas en las 8 imágenes (confianzas
extremas, p(ok) ≈ 1.0000 en las conformes y ≈ 0.0000 en las defectuosas),
lo que confirma que son el mismo modelo en dos formatos y que la entrada
correcta es píxeles 0–255 sin reescalar (así alimenta `src/predict.py`).

## 7. Matriz de confusión y análisis de errores — PENDIENTE DE EJECUCIÓN

Se completará con la salida de `src/evaluate.py` sobre `data/test` (N=715):

- Matriz 2×2 (filas = real, columnas = predicción; orden `def_front`,
  `ok_front`) y su figura en
  `results/evaluation_fine_tuning_confusion.png`.
- **Falsos negativos** (defectuosa → ok): conteo y, si los hay, listado de
  archivos con su probabilidad, para revisarlos a mano. Es el error
  crítico: una pieza fisurada que pasa a ensamble.
- **Falsos positivos** (ok → defectuosa): conteo y revisión. Cuestan
  retrabajo, no un fallo en campo.
- Recall por clase, con énfasis en el recall de `def_front`.
- Comparación directa contra los valores del §5: si la reproducción difiere
  en más de ~1 punto, se investiga (preprocesamiento, pesos, split) antes
  de publicar nada.

## 8. Cómo reproducirlo (paso a paso)

Todo desde una terminal Linux con Python 3.12. El dataset es el único paso
que necesita una cuenta (Kaggle); el resto no necesita credenciales.

```bash
# 1. Clonar el repo
git clone https://github.com/Alfredo-ctrl/inspeccion-industrial.git
cd inspeccion-industrial

# 2. Conseguir el dataset (REQUIERE CUENTA DE KAGGLE — ver "Qué falta" abajo).
#    Opción A: con la Kaggle CLI y kaggle.json en ~/.kaggle/
kaggle datasets download -d ravirajsinh45/real-life-industrial-dataset-of-casting-product
unzip -q real-life-industrial-dataset-of-casting-product.zip -d data/raw
#    Opción B: descargar el ZIP desde la página del dataset en Kaggle y
#    descomprimirlo en data/raw/
#    Después, organizarlo en data/train y data/test:
python src/download_dataset.py
#    Verificar los conteos (deben ser exactos):
#    train: 2875 ok_front + 3758 def_front = 6633
#    test:   262 ok_front +  453 def_front =  715
find data/train data/test -type f | wc -l   # debe dar 7348
ls data/test/ok_front | wc -l              # 262
ls data/test/def_front | wc -l             # 453

# 3. Crear el entorno (si /tmp es pequeño, usar TMPDIR fuera de /tmp)
python3 -m venv venv
source venv/bin/activate
export TMPDIR=$PWD/.tmp && mkdir -p $TMPDIR
pip install tensorflow-cpu scikit-learn matplotlib Pillow numpy

# 4. Correr el script de evaluación
python src/evaluate.py
#    Salidas: results/evaluation_fine_tuning.json
#             results/evaluation_fine_tuning_confusion.png

# 5. (Opcional) Verificar que el .h5 da lo mismo que el .keras
python src/evaluate.py --model modelo_inspeccion_industrial.h5
```

Tiempo estimado de la evaluación una vez descargado el dataset: **5–15
minutos en CPU** (inferencia de 715 imágenes a 128×128 con MobileNetV2;
la prueba de humo de 8 imágenes tardó ~20 s incluyendo la carga de
TensorFlow). No se entrena nada.

## 9. QUÉ FALTA para completar este reporte

1. **El dataset de prueba (único bloqueo real).** Conseguir el ZIP de
   Kaggle "Casting Product Image Data for Quality Inspection"
   (ravirajsinh45/real-life-industrial-dataset-of-casting-product) y
   descomprimirlo en `data/raw/`, o pedirle a alguien con cuenta de Kaggle
   que lo descargue. Las dos URLs automáticas de `src/download_dataset.py`
   están rotas (el repo de GitHub del autor ya no existe, 404; el bundle
   de Kaggle en GCS da 403 sin autenticación). **Recomendación:** arreglar
   `src/download_dataset.py` para que falle con un mensaje claro que pida
   la descarga manual desde Kaggle, en vez de dos URLs muertas.
2. **Correr `src/evaluate.py`** con el dataset en su sitio y pegar sus
   salidas en los §4 y §7 de este reporte (tabla, matriz, FN/FP).
3. **Decidir qué hacer con las demás arquitecturas.** El repo solo publica
   los pesos del fine-tuned. Reproducir MLP/CNN/transfer-learning exigiría
   reentrenar las fases 1–5a con `src/train.py` (horas de CPU, y el
   entrenamiento original fue en Colab con GPU). Lo razonable: el reporte
   reproduce solo el modelo final; las cifras antiguas de las demás fases
   se dejan en `results/results.json` como histórico, sin volver al README,
   o se reentrenan en otro momento con GPU.
4. **Publicar.** Cuando el §4 tenga cifras medidas: copiar este archivo a
   `evaluation_report.md` en la raíz del repo (o a `docs/`), copiar
   `src/evaluate.py` a `src/`, subir `results/evaluation_fine_tuning.json`
   y la figura de la matriz, y actualizar el README restaurando solo las
   cifras medidas del fine-tuned con enlace directo a este reporte.
