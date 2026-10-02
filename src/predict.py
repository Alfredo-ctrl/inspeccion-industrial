import sys
import os
import numpy as np
from tensorflow import keras
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "modelo_inspeccion_industrial.h5")
FALLBACK_PATH = os.path.join(BASE_DIR, "models", "final_model.keras")
IMG_SIZE = 128
CLASS_NAMES = ["def_front", "ok_front"]
LABELS = {"def_front": "DEFECTUOSA", "ok_front": "CORRECTA"}


def load_model(model_path=MODEL_PATH):
    if os.path.exists(model_path):
        return keras.models.load_model(model_path)
    return keras.models.load_model(FALLBACK_PATH)


def predict_image(model, image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)[0][0]

    if prediction > 0.5:
        class_idx = 1
        confidence = prediction
    else:
        class_idx = 0
        confidence = 1 - prediction

    class_name = CLASS_NAMES[class_idx]
    label = LABELS[class_name]

    return label, float(confidence)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python predict.py <ruta_imagen>")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"Error: no se encontró {image_path}")
        sys.exit(1)

    model = load_model()
    label, confidence = predict_image(model, image_path)
    print(f"\nResultado: {label}")
    print(f"Confianza: {confidence*100:.1f}%")
