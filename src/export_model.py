import os
import shutil
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H5_PATH = os.path.join(BASE_DIR, "modelo_inspeccion_industrial.h5")
KERAS_PATH = os.path.join(BASE_DIR, "models", "final_model.keras")
HF_H5 = os.path.join(BASE_DIR, "huggingface", "modelo_inspeccion_industrial.h5")

def ensure_model_files():
    if not os.path.exists(KERAS_PATH):
        raise FileNotFoundError(f"No se encontró {KERAS_PATH}")

    orig_model = keras.models.load_model(KERAS_PATH)

    inputs = keras.Input(shape=(128, 128, 3), name='input_layer')
    x = layers.Rescaling(scale=1./127.5, offset=-1.0, name='rescaling')(inputs)

    base_model = orig_model.get_layer('mobilenetv2_1.00_128')
    pool = orig_model.get_layer('global_average_pooling2d_2')
    dense_1 = orig_model.get_layer('dense_18')
    dropout = orig_model.get_layer('dropout_6')
    dense_2 = orig_model.get_layer('dense_19')

    x = base_model(x)
    x = pool(x)
    x = dense_1(x)
    x = dropout(x)
    outputs = dense_2(x)

    clean_model = keras.Model(inputs, outputs)
    clean_model.save(H5_PATH)
    shutil.copy2(H5_PATH, HF_H5)
    print(f"Modelo exportado correctamente:")
    print(f"  {H5_PATH} ({os.path.getsize(H5_PATH)/1024/1024:.2f} MB)")
    print(f"  {HF_H5} ({os.path.getsize(HF_H5)/1024/1024:.2f} MB)")

if __name__ == "__main__":
    ensure_model_files()
