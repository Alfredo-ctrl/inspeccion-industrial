import nbformat as nbf
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOKS_DIR = os.path.join(BASE_DIR, "notebooks")
os.makedirs(NOTEBOOKS_DIR, exist_ok=True)

nb = nbf.v4.new_notebook()

def md(text):
    nb.cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text):
    nb.cells.append(nbf.v4.new_code_cell(text.strip()))

md("""# Proyecto Final: Inspección Industrial y Control de Calidad mediante Deep Learning
### Versión Optimizada para Google Colab (GPU / TPU)
**Materia:** Inspección Industrial y Control  
**Alumno:** Alfredo Ramos Olivo  
**Profesor:** Guillermo R. Aragón Pacheco  

---
### Instrucciones de Ejecución en Colab:
1. En el menú superior, ve a **Entorno de ejecución** > **Cambiar tipo de entorno de ejecución** y selecciona **T4 GPU**.
2. Ejecuta cada celda en orden secuencial (Shift + Enter).
3. Al finalizar, la última celda descargará automáticamente el archivo `modelo_inspeccion_industrial.h5` y lanzará un enlace público en Gradio.
""")

md("## 1. Verificación de Aceleración por Hardware e Instalación de Dependencias")
code("""!nvidia-smi
!pip install -q tensorflow numpy pandas matplotlib scikit-learn pillow gradio gdown""")

md("## 2. Descarga y Organización Automática del Dataset (Kaggle Casting Data)")
code("""import os, urllib.request, zipfile, shutil

!mkdir -p data/raw
url = 'https://www.kaggle.com/api/v1/datasets/download/ravirajsinh45/real-life-industrial-dataset-of-casting-product'
zip_dest = 'data/raw/casting_data.zip'

if not os.path.exists(zip_dest):
    print("Descargando dataset de fundición...")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=300) as resp, open(zip_dest, 'wb') as f:
        shutil.copyfileobj(resp, f)
    print("Descarga completa.")

with zipfile.ZipFile(zip_dest, 'r') as zf:
    zf.extractall('data/raw/extracted')

src_base = 'data/raw/extracted/casting_data/casting_data'
for split in ['train', 'test']:
    for cls in ['ok_front', 'def_front']:
        src = os.path.join(src_base, split, cls)
        dst = os.path.join('data', split, cls)
        os.makedirs(dst, exist_ok=True)
        for f in os.listdir(src):
            if f.lower().endswith(('.jpg','.jpeg','.png')):
                shutil.copy2(os.path.join(src, f), os.path.join(dst, f))

print("Dataset organizado correctamente en data/train y data/test:")
!ls -lh data/train/ok_front | wc -l
!ls -lh data/train/def_front | wc -l""")

md("## 3. Preparación y Normalización de Datos")
code("""import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

np.random.seed(42)
tf.random.set_seed(42)

IMG_SIZE = 128
BATCH_SIZE = 32

train_ds = keras.utils.image_dataset_from_directory(
    'data/train',
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='binary',
    validation_split=0.2,
    subset='training',
    seed=42,
)
val_ds = keras.utils.image_dataset_from_directory(
    'data/train',
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='binary',
    validation_split=0.2,
    subset='validation',
    seed=42,
)
test_ds = keras.utils.image_dataset_from_directory(
    'data/test',
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='binary',
    seed=42,
)

class_names = ['DEFECTUOSA (def_front)', 'CORRECTA (ok_front)']
normalization = layers.Rescaling(1./255)
train_norm = train_ds.map(lambda x, y: (normalization(x), y)).prefetch(tf.data.AUTOTUNE)
val_norm = val_ds.map(lambda x, y: (normalization(x), y)).prefetch(tf.data.AUTOTUNE)
test_norm = test_ds.map(lambda x, y: (normalization(x), y)).prefetch(tf.data.AUTOTUNE)""")

md("## 4. Clase 5 — MLP (Perceptrón Multicapa Base)")
code("""mlp = keras.Sequential([
    layers.Flatten(input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.Dense(256, activation='relu'),
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])
mlp.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history_mlp = mlp.fit(train_norm, validation_data=val_norm, epochs=15)""")

md("## 5. Clase 6 — Overfitting y Regularización con Dropout")
code("""mlp_dropout = keras.Sequential([
    layers.Flatten(input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1, activation='sigmoid')
])
mlp_dropout.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history_do = mlp_dropout.fit(train_norm, validation_data=val_norm, epochs=20)""")

md("## 6. Clase 7 — Matriz de Confusión y Análisis de Falsos Negativos")
code("""y_true, y_pred = [], []
for images, labels in test_norm:
    preds = mlp.predict(images, verbose=0)
    y_true.extend(labels.numpy().flatten())
    y_pred.extend((preds.flatten() > 0.5).astype(int))

cm = confusion_matrix(y_true, y_pred)
print("Classification Report MLP:")
print(classification_report(y_true, y_pred, target_names=['Defectuosa', 'Correcta']))

fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap=plt.cm.Blues)
plt.colorbar(im)
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['Defectuosa', 'Correcta'])
ax.set_yticklabels(['Defectuosa', 'Correcta'])
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max()/2 else "black")
ax.set_ylabel('Real')
ax.set_xlabel('Predicción')
plt.title('Matriz de Confusión (MLP)')
plt.show()""")

md("## 7. Clase 8 — CNN (Red Neuronal Convolucional)")
code("""cnn = keras.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])
cnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history_cnn = cnn.fit(train_norm, validation_data=val_norm, epochs=20)""")

md("## 8. Clase 9 — Guardado de la Arquitectura Base")
code("""cnn.save('modelo_cnn_base.h5')
print("Modelo guardado como modelo_cnn_base.h5")""")

md("## 9. Clase 10 — Data Augmentation")
code("""data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomTranslation(0.05, 0.05),
])
train_aug = train_norm.map(lambda x, y: (data_augmentation(x, training=True), y)).prefetch(tf.data.AUTOTUNE)""")

md("## 10. Clase 11 — Tuning de Learning Rate con Optimizador Adam")
code("""cnn_aug = keras.models.clone_model(cnn)
optimizer = keras.optimizers.Adam(learning_rate=0.0005)
cnn_aug.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])

callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
]
history_aug = cnn_aug.fit(train_aug, validation_data=val_norm, epochs=25, callbacks=callbacks)""")

md("## 11. Clase 12 — Transfer Learning con MobileNetV2 y Fine-Tuning")
code("""base_model = keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = keras.applications.mobilenet_v2.preprocess_input(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation='sigmoid')(x)

model_final = keras.Model(inputs, outputs)
model_final.compile(optimizer=keras.optimizers.Adam(1e-3), loss='binary_crossentropy', metrics=['accuracy'])

train_aug_raw = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y)).prefetch(tf.data.AUTOTUNE)
history_frozen = model_final.fit(train_aug_raw, validation_data=val_ds, epochs=10)

# Fine-Tuning
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model_final.compile(optimizer=keras.optimizers.Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])
history_ft = model_final.fit(
    train_aug_raw, validation_data=val_ds,
    epochs=15, callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]
)""")

md("## 12. Guardado Oficial del Modelo Final Requerido por la Entrega")
code("""model_final.save('modelo_inspeccion_industrial.h5')
print("Modelo guardado como: modelo_inspeccion_industrial.h5")
try:
    from google.colab import files
    files.download('modelo_inspeccion_industrial.h5')
except Exception as e:
    print("Descarga local directa disponible.")""")

md("## 13. Despliegue de Interfaz Web en Vivo con Gradio (Enlace Público)")
code("""import gradio as gr
from PIL import Image

def predict_colab(image):
    if image is None: return "Carga una imagen", "0%"
    img = Image.fromarray(image).convert("RGB").resize((128, 128))
    arr = np.expand_dims(np.array(img)/255.0, axis=0)
    pred = float(model_final.predict(arr, verbose=0)[0][0])
    label = "CORRECTA" if pred > 0.5 else "DEFECTUOSA"
    conf = pred if pred > 0.5 else (1.0 - pred)
    return label, f"{conf*100:.2f}%"

demo = gr.Interface(
    fn=predict_colab,
    inputs=gr.Image(type="numpy", label="Fotografía de Pieza Industrial"),
    outputs=[gr.Label(label="Diagnóstico"), gr.Text(label="Confianza")],
    title="Inspección Industrial & Control de Calidad",
    description="Sistema automatizado de control de calidad para piezas de fundición."
)
demo.launch(share=True)""")

out = os.path.join(NOTEBOOKS_DIR, "colab_training.ipynb")
with open(out, "w") as f:
    nbf.write(nb, f)
print(f"Colab notebook created at {out}")
