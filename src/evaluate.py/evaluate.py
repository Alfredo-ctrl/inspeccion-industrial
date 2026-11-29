#!/usr/bin/env python3
"""Evaluacion del modelo final de inspeccion-industrial sobre el split de prueba.

Reproduce la evaluacion del modelo fine-tuned (MobileNetV2) sobre las 715
imagenes de prueba del dataset "Casting Product Image Data for Quality
Inspection" (Kaggle), sin reentrenar nada: carga los pesos publicados en el
repo y mide sobre data/test.

Uso (desde la raiz del repo clonado):
    python src/evaluate.py [--model models/final_model.keras] [--data data/test]

Salidas:
    - Imprime el classification report y la matriz de confusion en consola.
    - Guarda results/evaluation_fine_tuning.json con todas las metricas.
    - Guarda results/evaluation_fine_tuning_confusion.png con la matriz.

Detalles que deben coincidir con src/train.py (fase 5):
    - Imagenes redimensionadas a 128x128, RGB, valores de pixel 0-255 SIN
      reescalar a 0-1: el grafo del modelo ya incluye
      mobilenet_v2.preprocess_input, igual que en el entrenamiento.
    - Orden de clases alfabetico (image_dataset_from_directory):
      def_front = 0, ok_front = 1. La salida sigmoide > 0.5 significa ok_front.
    - Umbral de decision 0.5, batch 32, sin shuffle en test.
    - La clase positiva para el analisis de falsos negativos es def_front:
      un falso negativo es una pieza defectuosa clasificada como ok
      (y_true = 0, y_pred = 1).

Requisitos: tensorflow-cpu, scikit-learn, matplotlib, Pillow, numpy.
"""

import argparse
import json
import os
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(BASE_DIR, "models", "final_model.keras")
ALT_MODEL = os.path.join(BASE_DIR, "modelo_inspeccion_industrial.h5")

IMG_SIZE = 128
BATCH_SIZE = 32
THRESHOLD = 0.5
# Orden alfabetico de image_dataset_from_directory: def_front = 0, ok_front = 1
CLASS_NAMES = ["def_front", "ok_front"]


def load_test_images(data_dir):
    """Carga data/test como arrays (N, 128, 128, 3) uint8 y etiquetas 0/1."""
    from PIL import Image

    images, labels = [], []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(f"No existe el directorio: {class_dir}")
        for fname in sorted(os.listdir(class_dir)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img = Image.open(os.path.join(class_dir, fname)).convert("RGB")
            img = img.resize((IMG_SIZE, IMG_SIZE))
            images.append(np.array(img, dtype=np.float32))
            labels.append(class_idx)
    if not images:
        raise ValueError(f"No se encontraron imagenes en {data_dir}")
    return np.stack(images), np.array(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="Ruta al modelo (.keras o .h5)")
    parser.add_argument("--data", default=os.path.join(BASE_DIR, "data", "test"),
                        help="Directorio data/test con subcarpetas def_front y ok_front")
    parser.add_argument("--out-dir", default=os.path.join(BASE_DIR, "results"),
                        help="Directorio donde guardar el JSON y la figura")
    args = parser.parse_args()

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import tensorflow as tf
    from tensorflow import keras
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, f1_score, precision_score,
                                 recall_score)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_path = args.model
    if not os.path.exists(model_path):
        if os.path.exists(ALT_MODEL):
            print(f"Modelo {model_path} no encontrado, usando {ALT_MODEL}")
            model_path = ALT_MODEL
        else:
            print(f"ERROR: no existe el modelo en {model_path}", file=sys.stderr)
            sys.exit(1)

    print(f"Modelo: {model_path}")
    print(f"Datos de prueba: {args.data}")
    model = keras.models.load_model(model_path)
    print(f"Entrada del modelo: {model.input_shape}, salida: {model.output_shape}")

    x_test, y_true = load_test_images(args.data)
    print(f"Imagenes de prueba cargadas: {len(y_true)} "
          f"({int((y_true == 0).sum())} def_front, {int((y_true == 1).sum())} ok_front)")

    # El modelo incluye mobilenet_v2.preprocess_input en el grafo: se alimenta
    # con pixeles 0-255 tal cual, igual que en src/train.py fase 5.
    probs = model.predict(x_test, batch_size=BATCH_SIZE, verbose=1).flatten()
    y_pred = (probs > THRESHOLD).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # cm[0, 0] = defectuosas detectadas (TP def), cm[0, 1] = falsos negativos
    # cm[1, 0] = falsos positivos, cm[1, 1] = ok correctas
    tn_def, fn, fp, tp_ok = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    print("\n" + classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                       zero_division=0))
    print("Matriz de confusion (filas = real, columnas = prediccion; "
          "orden: def_front, ok_front):")
    print(cm)
    print(f"\nFalsos negativos (defectuosa clasificada como ok): {fn}")
    print(f"Falsos positivos (ok clasificada como defectuosa): {fp}")

    metrics = {
        "model": os.path.basename(model_path),
        "n_test": int(len(y_true)),
        "n_def_front": int((y_true == 0).sum()),
        "n_ok_front": int((y_true == 1).sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_def_front": float(report["def_front"]["precision"]),
        "recall_def_front": float(report["def_front"]["recall"]),
        "f1_def_front": float(report["def_front"]["f1-score"]),
        "precision_ok_front": float(report["ok_front"]["precision"]),
        "recall_ok_front": float(report["ok_front"]["recall"]),
        "f1_ok_front": float(report["ok_front"]["f1-score"]),
        "confusion_matrix": [[int(v) for v in row] for row in cm],
        "true_positives_def": int(tn_def),
        "false_negatives": int(fn),
        "false_positives": int(fp),
        "true_negatives_ok": int(tp_ok),
        "threshold": THRESHOLD,
        "image_size": IMG_SIZE,
        "tensorflow_version": tf.__version__,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "evaluation_fine_tuning.json")
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetricas guardadas en: {json_path}")

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("MobileNetV2 Fine-Tuned - Matriz de Confusion (test, N=715)")
    plt.colorbar(im, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES, rotation=45)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(CLASS_NAMES)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_ylabel("Real")
    ax.set_xlabel("Prediccion")
    plt.tight_layout()
    fig_path = os.path.join(args.out_dir, "evaluation_fine_tuning_confusion.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figura guardada en: {fig_path}")


if __name__ == "__main__":
    main()
