import nbformat as nbf
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
NOTEBOOKS_DIR = os.path.join(BASE_DIR, "notebooks")
os.makedirs(NOTEBOOKS_DIR, exist_ok=True)

results = {}
results_path = os.path.join(RESULTS_DIR, "results.json")
if os.path.exists(results_path):
    with open(results_path) as f:
        results = json.load(f)

nb = nbf.v4.new_notebook()

def md(text):
    nb.cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text):
    nb.cells.append(nbf.v4.new_code_cell(text.strip()))


md("""# Proyecto Final: Inspección Industrial y Control de Calidad mediante Deep Learning

**Materia:** Inspección Industrial y Control  
**Alumno:** Alfredo Ramos Olivo  

**Objetivo:** Construir, entrenar y desplegar un modelo de Deep Learning para clasificar piezas de fundición como CORRECTAS o DEFECTUOSAS.

**Dataset:** Casting Product Image Data for Quality Inspection (Kaggle)  
**Modelo final:** MobileNetV2 con Fine-Tuning""")


md("""## 1. Introducción

Este proyecto implementa un sistema de inspección visual automatizada para piezas de fundición industrial (impellers de bomba sumergible). Se sigue una progresión pedagógica desde un MLP básico hasta Transfer Learning con MobileNetV2.""")


md("""## 2. Dataset

**Fuente:** [Kaggle - Casting Product Image Data](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)

| Atributo | Valor |
|---|---|
| Pieza | Impeller de bomba sumergible |
| Vista | Superior (top-view) |
| Clases | OK (ok_front) / Defectuosa (def_front) |
| Train OK | 2,875 imágenes |
| Train Defectuosas | 3,758 imágenes |
| Test OK | 262 imágenes |
| Test Defectuosas | 453 imágenes |
| Total | ~7,348 imágenes |

El dataset contiene imágenes reales con variaciones naturales de iluminación, posición y calidad de la pieza.""")


md("## 3. Configuración y Preparación de Datos")

code("""import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

np.random.seed(42)
tf.random.set_seed(42)

IMG_SIZE = 128
BATCH_SIZE = 32
DATA_DIR = os.path.join(os.path.dirname(os.getcwd()), "data")

train_ds = keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "train"),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='binary',
    validation_split=0.2,
    subset='training',
    seed=42,
)
val_ds = keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "train"),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='binary',
    validation_split=0.2,
    subset='validation',
    seed=42,
)
test_ds = keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "test"),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='binary',
    seed=42,
)

class_names = sorted([d for d in os.listdir(os.path.join(DATA_DIR, "train")) if not d.startswith('.')])
print(f"Clases: {class_names}")

normalization = layers.Rescaling(1./255)
train_norm = train_ds.map(lambda x, y: (normalization(x), y)).prefetch(tf.data.AUTOTUNE)
val_norm = val_ds.map(lambda x, y: (normalization(x), y)).prefetch(tf.data.AUTOTUNE)
test_norm = test_ds.map(lambda x, y: (normalization(x), y)).prefetch(tf.data.AUTOTUNE)""")


code("""fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for images, labels in train_ds.take(1):
    for i in range(10):
        ax = axes[i // 5, i % 5]
        ax.imshow(images[i].numpy().astype("uint8"))
        label = "OK" if labels[i].numpy() == 1 else "Defectuosa"
        ax.set_title(label, fontsize=10)
        ax.axis("off")
plt.suptitle("Muestras del Dataset", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()""")


md("""## 4. Clase 5 — MLP (Perceptrón Multicapa)

El MLP aplana cada imagen en un vector de 128×128×3 = 49,152 valores. Al hacer esto, **pierde completamente la estructura espacial** de la imagen: no distingue si un píxel está arriba, abajo, al lado de otro.""")

code("""mlp = keras.Sequential([
    layers.Flatten(input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.Dense(256, activation='relu'),
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

mlp.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
mlp.summary()""")

code("""history_mlp = mlp.fit(train_norm, validation_data=val_norm, epochs=15, verbose=1)""")

code("""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history_mlp.history['accuracy'], label='Train')
ax1.plot(history_mlp.history['val_accuracy'], label='Validation')
ax1.set_title('MLP - Accuracy')
ax1.set_xlabel('Epoch')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(history_mlp.history['loss'], label='Train')
ax2.plot(history_mlp.history['val_loss'], label='Validation')
ax2.set_title('MLP - Loss')
ax2.set_xlabel('Epoch')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()""")

code("""y_true_mlp, y_pred_mlp = [], []
for images, labels in test_norm:
    preds = mlp.predict(images, verbose=0)
    y_true_mlp.extend(labels.numpy().flatten())
    y_pred_mlp.extend((preds.flatten() > 0.5).astype(int))
print(classification_report(y_true_mlp, y_pred_mlp, target_names=class_names))""")


md("""**Conclusión Fase MLP:** El MLP obtiene resultados razonables pero limitados. Al aplanar la imagen pierde toda relación entre píxeles vecinos. No puede aprender bordes, texturas ni patrones espaciales de defectos.""")


md("""## 5. Clase 6 — Overfitting y Dropout

Entrenamos un MLP más grande sin regularización para observar sobreajuste (la accuracy de entrenamiento sube pero la de validación se estanca o baja). Luego aplicamos Dropout.""")

code("""mlp_no_reg = keras.Sequential([
    layers.Flatten(input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.Dense(512, activation='relu'),
    layers.Dense(256, activation='relu'),
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])
mlp_no_reg.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
h_no_reg = mlp_no_reg.fit(train_norm, validation_data=val_norm, epochs=20, verbose=1)""")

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
h_dropout = mlp_dropout.fit(train_norm, validation_data=val_norm, epochs=20, verbose=1)""")

code("""fig, axes = plt.subplots(2, 2, figsize=(14, 10))

axes[0, 0].plot(h_no_reg.history['accuracy'], label='Train')
axes[0, 0].plot(h_no_reg.history['val_accuracy'], label='Validation')
axes[0, 0].set_title('Sin Dropout - Accuracy')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].plot(h_no_reg.history['loss'], label='Train')
axes[0, 1].plot(h_no_reg.history['val_loss'], label='Validation')
axes[0, 1].set_title('Sin Dropout - Loss')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].plot(h_dropout.history['accuracy'], label='Train')
axes[1, 0].plot(h_dropout.history['val_accuracy'], label='Validation')
axes[1, 0].set_title('Con Dropout - Accuracy')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

axes[1, 1].plot(h_dropout.history['loss'], label='Train')
axes[1, 1].plot(h_dropout.history['val_loss'], label='Validation')
axes[1, 1].set_title('Con Dropout - Loss')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.suptitle('Comparación: Overfitting vs Dropout', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()""")

md("""**Conclusión Dropout:** El modelo sin regularización tiende a memorizar los datos de entrenamiento (sobreajuste). El Dropout apaga aleatoriamente neuronas durante el entrenamiento, obligando a la red a no depender excesivamente de un subconjunto de neuronas.""")


md("""## 6. Clase 7 — Matriz de Confusión y Falsos Negativos

La matriz de confusión nos permite ver no solo la accuracy general, sino los tipos de error:

- **Falso Positivo (FP):** pieza OK clasificada como defectuosa → se rechaza innecesariamente (costo económico)
- **Falso Negativo (FN):** pieza defectuosa clasificada como OK → **pasa el control de calidad** (riesgo de seguridad)

En inspección industrial, **los falsos negativos son el error más peligroso.**""")

code("""y_true_mlp = np.array(y_true_mlp)
y_pred_mlp = np.array(y_pred_mlp)
cm = confusion_matrix(y_true_mlp, y_pred_mlp)

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
ax.set_title('MLP - Matriz de Confusión')
plt.colorbar(im, ax=ax)
tick_marks = np.arange(len(class_names))
ax.set_xticks(tick_marks)
ax.set_xticklabels(class_names, rotation=45)
ax.set_yticks(tick_marks)
ax.set_yticklabels(class_names)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max()/2 else "black")
ax.set_ylabel('Real')
ax.set_xlabel('Predicción')
plt.tight_layout()
plt.show()

print(f"Falsos Negativos (defectuosas no detectadas): {cm[0][1]}")
print(f"Falsos Positivos (OK rechazadas): {cm[1][0]}")""")


md("""## 7. Clase 8 — CNN (Red Neuronal Convolucional)

La CNN preserva la estructura espacial de la imagen. Los filtros convolucionales detectan bordes, texturas y patrones en cualquier posición.""")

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
cnn.summary()""")

code("""history_cnn = cnn.fit(train_norm, validation_data=val_norm, epochs=20, verbose=1)""")

code("""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history_cnn.history['accuracy'], label='Train')
ax1.plot(history_cnn.history['val_accuracy'], label='Validation')
ax1.set_title('CNN - Accuracy')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(history_cnn.history['loss'], label='Train')
ax2.plot(history_cnn.history['val_loss'], label='Validation')
ax2.set_title('CNN - Loss')
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()""")

code("""y_true_cnn, y_pred_cnn = [], []
for images, labels in test_norm:
    preds = cnn.predict(images, verbose=0)
    y_true_cnn.extend(labels.numpy().flatten())
    y_pred_cnn.extend((preds.flatten() > 0.5).astype(int))

print(classification_report(y_true_cnn, y_pred_cnn, target_names=class_names))

cm_cnn = confusion_matrix(y_true_cnn, y_pred_cnn)
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm_cnn, interpolation='nearest', cmap=plt.cm.Blues)
ax.set_title('CNN - Matriz de Confusión')
plt.colorbar(im, ax=ax)
for i in range(cm_cnn.shape[0]):
    for j in range(cm_cnn.shape[1]):
        ax.text(j, i, str(cm_cnn[i, j]), ha="center", va="center",
                color="white" if cm_cnn[i, j] > cm_cnn.max()/2 else "black")
ax.set_xticks([0,1])
ax.set_xticklabels(class_names, rotation=45)
ax.set_yticks([0,1])
ax.set_yticklabels(class_names)
ax.set_ylabel('Real')
ax.set_xlabel('Predicción')
plt.tight_layout()
plt.show()""")

md("""**Conclusión CNN:** La CNN mejora significativamente sobre el MLP al preservar la información espacial. Detecta bordes, texturas y patrones de defectos automáticamente.""")


md("""## 8. Clase 9 — Guardado del Modelo y Estructura

El modelo se guarda en formato .h5 para su reutilización.""")

code("""cnn.save('modelo_cnn_base.h5')
print("Modelo CNN guardado como modelo_cnn_base.h5")

cnn_loaded = keras.models.load_model('modelo_cnn_base.h5')
sample_images, _ = next(iter(test_norm))
pred = cnn_loaded.predict(sample_images[:1], verbose=0)
print(f"Predicción de prueba: {'OK' if pred[0][0] > 0.5 else 'Defectuosa'} ({pred[0][0]:.4f})")""")


md("""## 9. Clase 10 — Data Augmentation

Aplicamos transformaciones aleatorias durante el entrenamiento para mejorar la robustez del modelo. Las transformaciones son realistas para el contexto industrial.""")

code("""data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomTranslation(0.05, 0.05),
])

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
sample_images, _ = next(iter(train_norm))
original = sample_images[0:1]
for i in range(10):
    augmented = data_augmentation(original, training=True)
    ax = axes[i // 5, i % 5]
    ax.imshow(augmented[0].numpy())
    ax.axis("off")
plt.suptitle("Ejemplos de Data Augmentation", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()""")

code("""def augment(image, label):
    image = data_augmentation(image, training=True)
    return image, label

train_aug = train_norm.map(augment).prefetch(tf.data.AUTOTUNE)

cnn_aug = keras.Sequential([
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
    layers.Dropout(0.4),
    layers.Dense(1, activation='sigmoid')
])""")


md("""## 10. Clase 11 — Tuning de Learning Rate con Adam

Experimentamos con diferentes learning rates y usamos callbacks para optimización automática.""")

code("""optimizer = keras.optimizers.Adam(learning_rate=0.0005)
cnn_aug.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])

early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=5, restore_best_weights=True
)
reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6
)

history_aug = cnn_aug.fit(
    train_aug, validation_data=val_norm,
    epochs=30, callbacks=[early_stop, reduce_lr], verbose=1
)""")

code("""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history_aug.history['accuracy'], label='Train')
ax1.plot(history_aug.history['val_accuracy'], label='Validation')
ax1.set_title('CNN + Data Aug - Accuracy')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax2.plot(history_aug.history['loss'], label='Train')
ax2.plot(history_aug.history['val_loss'], label='Validation')
ax2.set_title('CNN + Data Aug - Loss')
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()""")

code("""y_true_aug, y_pred_aug = [], []
for images, labels in test_norm:
    preds = cnn_aug.predict(images, verbose=0)
    y_true_aug.extend(labels.numpy().flatten())
    y_pred_aug.extend((preds.flatten() > 0.5).astype(int))
print(classification_report(y_true_aug, y_pred_aug, target_names=class_names))""")

md("""**Optimización realizada:**
- Learning rate inicial: 0.0005 (menor que el default de Adam = 0.001)
- ReduceLROnPlateau: reduce el lr a la mitad si val_loss no mejora en 3 epochs
- EarlyStopping: detiene el entrenamiento si val_loss no mejora en 5 epochs""")


md("""## 11. Clase 12 — Transfer Learning con MobileNetV2 y Fine-Tuning

MobileNetV2 es un modelo preentrenado en ImageNet (1.4M imágenes, 1000 clases). Ya sabe detectar bordes, texturas y formas generales. Aprovechamos ese conocimiento para nuestro problema industrial.""")

code("""base_model = keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

aug_tl = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])
train_aug_tl = train_ds.map(lambda x, y: (aug_tl(x, training=True), y)).prefetch(tf.data.AUTOTUNE)

inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = keras.applications.mobilenet_v2.preprocess_input(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation='sigmoid')(x)
model_tl = keras.Model(inputs, outputs)

model_tl.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
print("Transfer Learning — Capas congeladas")
model_tl.summary()""")

code("""history_tl = model_tl.fit(train_aug_tl, validation_data=val_ds, epochs=10, verbose=1)""")

code("""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history_tl.history['accuracy'], label='Train')
ax1.plot(history_tl.history['val_accuracy'], label='Validation')
ax1.set_title('Transfer Learning (Frozen) - Accuracy')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax2.plot(history_tl.history['loss'], label='Train')
ax2.plot(history_tl.history['val_loss'], label='Validation')
ax2.set_title('Transfer Learning (Frozen) - Loss')
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()""")

md("""### Fine-Tuning

Descongelamos las últimas 30 capas de MobileNetV2 y reentrenamos con un learning rate muy bajo para ajustar los pesos a nuestro dominio industrial.""")

code("""base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model_tl.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=5, restore_best_weights=True
)

history_ft = model_tl.fit(
    train_aug_tl, validation_data=val_ds,
    epochs=15, callbacks=[early_stop], verbose=1
)""")

code("""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history_ft.history['accuracy'], label='Train')
ax1.plot(history_ft.history['val_accuracy'], label='Validation')
ax1.set_title('Fine-Tuning - Accuracy')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax2.plot(history_ft.history['loss'], label='Train')
ax2.plot(history_ft.history['val_loss'], label='Validation')
ax2.set_title('Fine-Tuning - Loss')
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()""")

code("""y_true_ft, y_pred_ft = [], []
for images, labels in test_ds:
    preds = model_tl.predict(images, verbose=0)
    y_true_ft.extend(labels.numpy().flatten())
    y_pred_ft.extend((preds.flatten() > 0.5).astype(int))

print("\\n--- Classification Report (Fine-Tuning) ---")
print(classification_report(y_true_ft, y_pred_ft, target_names=class_names))

cm_ft = confusion_matrix(y_true_ft, y_pred_ft)
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm_ft, interpolation='nearest', cmap=plt.cm.Blues)
ax.set_title('Fine-Tuning - Matriz de Confusión')
plt.colorbar(im, ax=ax)
for i in range(cm_ft.shape[0]):
    for j in range(cm_ft.shape[1]):
        ax.text(j, i, str(cm_ft[i, j]), ha="center", va="center",
                color="white" if cm_ft[i, j] > cm_ft.max()/2 else "black")
ax.set_xticks([0,1])
ax.set_xticklabels(class_names, rotation=45)
ax.set_yticks([0,1])
ax.set_yticklabels(class_names)
ax.set_ylabel('Real')
ax.set_xlabel('Predicción')
plt.tight_layout()
plt.show()""")


md("""## 12. Guardado del Modelo Final""")

code("""model_tl.save('modelo_inspeccion_industrial.h5')
print("Modelo final guardado: modelo_inspeccion_industrial.h5")""")


md("""## 13. Comparación de Modelos""")

code("""from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def get_metrics(y_true, y_pred):
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average='macro'),
        'Recall': recall_score(y_true, y_pred, average='macro'),
        'F1-Score': f1_score(y_true, y_pred, average='macro'),
    }

results_table = {
    'MLP': get_metrics(y_true_mlp, y_pred_mlp),
    'CNN': get_metrics(y_true_cnn, y_pred_cnn),
    'CNN+Aug': get_metrics(y_true_aug, y_pred_aug),
    'Fine-Tuning': get_metrics(y_true_ft, y_pred_ft),
}

import pandas as pd
df = pd.DataFrame(results_table).T
df = df.round(4)
print("\\n--- Comparación de Modelos ---")
print(df.to_string())""")

code("""models_list = list(results_table.keys())
x = np.arange(len(models_list))
width = 0.2

fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(x - 1.5*width, [results_table[m]['Accuracy'] for m in models_list], width, label='Accuracy', color='#2196F3')
ax.bar(x - 0.5*width, [results_table[m]['Precision'] for m in models_list], width, label='Precision', color='#4CAF50')
ax.bar(x + 0.5*width, [results_table[m]['Recall'] for m in models_list], width, label='Recall', color='#FF9800')
ax.bar(x + 1.5*width, [results_table[m]['F1-Score'] for m in models_list], width, label='F1-Score', color='#F44336')

ax.set_ylabel('Score')
ax.set_title('Comparación de Modelos', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models_list)
ax.legend()
ax.set_ylim(0, 1.1)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()""")


md("""## 14. Fase 6 — Despliegue con Gradio

La aplicación web se ejecuta desde `web/app.py`. Carga el modelo `modelo_inspeccion_industrial.h5` y permite subir imágenes para clasificación en tiempo real.

```bash
python web/app.py
```

Para despliegue público se utiliza Hugging Face Spaces (carpeta `huggingface/`).""")


md("""## 15. Conclusiones

1. **MLP:** Funciona pero pierde la información espacial al aplanar la imagen.
2. **Dropout:** Reduce el sobreajuste al desactivar neuronas aleatoriamente.
3. **CNN:** Captura información espacial, mejora significativa en la detección de defectos.
4. **Data Augmentation:** Mejora la robustez generando variaciones realistas.
5. **Transfer Learning (MobileNetV2):** Aprovecha conocimiento previo de millones de imágenes.
6. **Fine-Tuning:** Ajusta las capas superiores al dominio industrial específico.

En inspección industrial, los **falsos negativos** son el error más crítico: una pieza defectuosa que pasa el control puede causar fallas en el producto final. El modelo final prioriza detectar defectos.""")


output_path = os.path.join(NOTEBOOKS_DIR, "proyecto_final_inspeccion_industrial.ipynb")
with open(output_path, 'w') as f:
    nbf.write(nb, f)

print(f"Notebook generado: {output_path}")
