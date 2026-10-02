import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

IMG_SIZE = 128
BATCH_SIZE = 32
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def load_data(subset, img_size=IMG_SIZE):
    data_path = os.path.join(DATA_DIR, subset)
    return keras.utils.image_dataset_from_directory(
        data_path,
        image_size=(img_size, img_size),
        batch_size=BATCH_SIZE,
        label_mode='binary',
        seed=SEED,
        shuffle=(subset == 'train'),
    )


def load_train_val():
    train_path = os.path.join(DATA_DIR, "train")
    train_ds = keras.utils.image_dataset_from_directory(
        train_path,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode='binary',
        validation_split=0.2,
        subset='training',
        seed=SEED,
    )
    val_ds = keras.utils.image_dataset_from_directory(
        train_path,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode='binary',
        validation_split=0.2,
        subset='validation',
        seed=SEED,
    )
    return train_ds, val_ds


def normalize(ds):
    normalization = layers.Rescaling(1./255)
    return ds.map(lambda x, y: (normalization(x), y)).prefetch(tf.data.AUTOTUNE)


def plot_history(history, title, filename):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history['accuracy'], label='Train')
    ax1.plot(history.history['val_accuracy'], label='Validation')
    ax1.set_title(f'{title} - Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history.history['loss'], label='Train')
    ax2.plot(history.history['val_loss'], label='Validation')
    ax2.set_title(f'{title} - Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


def evaluate_model(model, test_ds, class_names):
    y_true = []
    y_pred = []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().flatten())
        y_pred.extend((preds.flatten() > 0.5).astype(int))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)
    return report, cm, y_true, y_pred


def plot_confusion_matrix(cm, class_names, title, filename):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title(title)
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
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


def phase1_mlp(train_ds, val_ds, test_ds, class_names):
    print("\n" + "="*60)
    print("FASE 1: MLP (Perceptrón Multicapa)")
    print("="*60)

    model = keras.Sequential([
        layers.Flatten(input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.Dense(256, activation='relu'),
        layers.Dense(128, activation='relu'),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()

    history = model.fit(train_ds, validation_data=val_ds, epochs=15, verbose=1)
    plot_history(history, "MLP", "mlp_training.png")

    report, cm, _, _ = evaluate_model(model, test_ds, class_names)
    plot_confusion_matrix(cm, class_names, "MLP - Matriz de Confusión", "mlp_confusion.png")

    print(f"\nMLP Test Accuracy: {report['accuracy']:.4f}")
    print(f"MLP Test F1 (macro): {report['macro avg']['f1-score']:.4f}")

    return {
        'accuracy': report['accuracy'],
        'precision': report['macro avg']['precision'],
        'recall': report['macro avg']['recall'],
        'f1': report['macro avg']['f1-score'],
        'history': history.history,
    }


def phase2_dropout(train_ds, val_ds, test_ds, class_names):
    print("\n" + "="*60)
    print("FASE 2: Overfitting y Dropout")
    print("="*60)

    model_no_reg = keras.Sequential([
        layers.Flatten(input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.Dense(512, activation='relu'),
        layers.Dense(256, activation='relu'),
        layers.Dense(128, activation='relu'),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model_no_reg.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    h_no_reg = model_no_reg.fit(train_ds, validation_data=val_ds, epochs=20, verbose=1)

    model_dropout = keras.Sequential([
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
    model_dropout.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    h_dropout = model_dropout.fit(train_ds, validation_data=val_ds, epochs=20, verbose=1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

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
    plt.savefig(os.path.join(RESULTS_DIR, "dropout_comparison.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: dropout_comparison.png")

    report_no, _, _, _ = evaluate_model(model_no_reg, test_ds, class_names)
    report_do, _, _, _ = evaluate_model(model_dropout, test_ds, class_names)

    print(f"\nSin Dropout - Test Acc: {report_no['accuracy']:.4f}, F1: {report_no['macro avg']['f1-score']:.4f}")
    print(f"Con Dropout - Test Acc: {report_do['accuracy']:.4f}, F1: {report_do['macro avg']['f1-score']:.4f}")

    return {
        'no_dropout': {'accuracy': report_no['accuracy'], 'f1': report_no['macro avg']['f1-score']},
        'with_dropout': {'accuracy': report_do['accuracy'], 'f1': report_do['macro avg']['f1-score']},
    }


def phase3_cnn(train_ds, val_ds, test_ds, class_names):
    print("\n" + "="*60)
    print("FASE 3: CNN (Red Neuronal Convolucional)")
    print("="*60)

    model = keras.Sequential([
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

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()

    history = model.fit(train_ds, validation_data=val_ds, epochs=20, verbose=1)
    plot_history(history, "CNN", "cnn_training.png")

    report, cm, _, _ = evaluate_model(model, test_ds, class_names)
    plot_confusion_matrix(cm, class_names, "CNN - Matriz de Confusión", "cnn_confusion.png")

    print(f"\nCNN Test Accuracy: {report['accuracy']:.4f}")
    print(classification_report(
        *evaluate_model(model, test_ds, class_names)[2:],
        target_names=class_names
    ))

    return model, {
        'accuracy': report['accuracy'],
        'precision': report['macro avg']['precision'],
        'recall': report['macro avg']['recall'],
        'f1': report['macro avg']['f1-score'],
        'history': history.history,
    }


def phase4_augmentation(train_ds_raw, val_ds, test_ds, class_names):
    print("\n" + "="*60)
    print("FASE 4: Data Augmentation y Optimización")
    print("="*60)

    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomTranslation(0.05, 0.05),
    ])

    def augment(image, label):
        image = data_augmentation(image, training=True)
        return image, label

    train_aug = train_ds_raw.map(augment).prefetch(tf.data.AUTOTUNE)

    model = keras.Sequential([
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
    ])

    optimizer = keras.optimizers.Adam(learning_rate=0.0005)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])

    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True
    )
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6
    )

    history = model.fit(
        train_aug, validation_data=val_ds,
        epochs=30, callbacks=[early_stop, reduce_lr], verbose=1
    )

    plot_history(history, "CNN + Data Augmentation", "augmentation_training.png")

    report, cm, _, _ = evaluate_model(model, test_ds, class_names)
    plot_confusion_matrix(cm, class_names, "CNN+Aug - Matriz de Confusión", "augmentation_confusion.png")

    print(f"\nCNN+Aug Test Accuracy: {report['accuracy']:.4f}")
    print(f"CNN+Aug Test F1 (macro): {report['macro avg']['f1-score']:.4f}")

    return model, {
        'accuracy': report['accuracy'],
        'precision': report['macro avg']['precision'],
        'recall': report['macro avg']['recall'],
        'f1': report['macro avg']['f1-score'],
    }


def phase5_transfer_learning(train_ds_raw, val_ds, test_ds, class_names):
    print("\n" + "="*60)
    print("FASE 5: Transfer Learning - MobileNetV2")
    print("="*60)

    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])

    def augment(image, label):
        image = data_augmentation(image, training=True)
        return image, label

    train_aug = train_ds_raw.map(augment).prefetch(tf.data.AUTOTUNE)

    base_model = keras.applications.MobileNetV2(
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

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    print("\n--- Transfer Learning (capas congeladas) ---")
    model.summary()

    history_tl = model.fit(
        train_aug, validation_data=val_ds, epochs=10, verbose=1
    )
    plot_history(history_tl, "Transfer Learning (Frozen)", "transfer_learning_training.png")

    report_tl, cm_tl, _, _ = evaluate_model(model, test_ds, class_names)
    plot_confusion_matrix(cm_tl, class_names, "Transfer Learning - Matriz de Confusión", "transfer_learning_confusion.png")

    print(f"\nTL Frozen - Test Accuracy: {report_tl['accuracy']:.4f}")
    print(f"TL Frozen - Test F1: {report_tl['macro avg']['f1-score']:.4f}")

    print("\n--- Fine-Tuning (descongelando últimas capas) ---")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True
    )

    history_ft = model.fit(
        train_aug, validation_data=val_ds,
        epochs=15, callbacks=[early_stop], verbose=1
    )
    plot_history(history_ft, "Fine-Tuning", "fine_tuning_training.png")

    report_ft, cm_ft, _, _ = evaluate_model(model, test_ds, class_names)
    plot_confusion_matrix(cm_ft, class_names, "Fine-Tuning - Matriz de Confusión", "fine_tuning_confusion.png")

    print(f"\nFine-Tuning - Test Accuracy: {report_ft['accuracy']:.4f}")
    print(f"Fine-Tuning - Test F1: {report_ft['macro avg']['f1-score']:.4f}")

    h5_path = os.path.join(BASE_DIR, "modelo_inspeccion_industrial.h5")
    model.save(h5_path)
    print(f"\nModelo final guardado en: modelo_inspeccion_industrial.h5")

    keras_path = os.path.join(MODELS_DIR, "final_model.keras")
    model.save(keras_path)
    print(f"Copia en: models/final_model.keras")

    return model, {
        'transfer_learning': {
            'accuracy': report_tl['accuracy'],
            'precision': report_tl['macro avg']['precision'],
            'recall': report_tl['macro avg']['recall'],
            'f1': report_tl['macro avg']['f1-score'],
        },
        'fine_tuning': {
            'accuracy': report_ft['accuracy'],
            'precision': report_ft['macro avg']['precision'],
            'recall': report_ft['macro avg']['recall'],
            'f1': report_ft['macro avg']['f1-score'],
        }
    }


def plot_model_comparison(all_results):
    models = []
    accuracies = []
    f1_scores = []
    precisions = []
    recalls = []

    def add(name, r):
        models.append(name)
        accuracies.append(r['accuracy'])
        f1_scores.append(r['f1'])
        precisions.append(r['precision'])
        recalls.append(r['recall'])

    add('MLP', all_results['mlp'])
    add('CNN', all_results['cnn'])
    add('CNN+Aug', all_results['augmentation'])
    add('Transfer\nLearning', all_results['transfer_learning']['transfer_learning'])
    add('Fine-\nTuning', all_results['transfer_learning']['fine_tuning'])

    x = np.arange(len(models))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', color='#2196F3')
    ax.bar(x - 0.5*width, precisions, width, label='Precision', color='#4CAF50')
    ax.bar(x + 0.5*width, recalls, width, label='Recall', color='#FF9800')
    ax.bar(x + 1.5*width, f1_scores, width, label='F1-Score', color='#F44336')

    ax.set_ylabel('Score')
    ax.set_title('Comparación de Modelos', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y')

    for i, (a, p, r, f) in enumerate(zip(accuracies, precisions, recalls, f1_scores)):
        ax.text(i - 1.5*width, a + 0.02, f'{a:.2f}', ha='center', va='bottom', fontsize=7)
        ax.text(i - 0.5*width, p + 0.02, f'{p:.2f}', ha='center', va='bottom', fontsize=7)
        ax.text(i + 0.5*width, r + 0.02, f'{r:.2f}', ha='center', va='bottom', fontsize=7)
        ax.text(i + 1.5*width, f + 0.02, f'{f:.2f}', ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: model_comparison.png")


def save_results_json(all_results):
    serializable = {}
    for key, val in all_results.items():
        if isinstance(val, dict):
            clean = {}
            for k, v in val.items():
                if k == 'history':
                    continue
                if isinstance(v, dict):
                    clean[k] = {kk: float(vv) if isinstance(vv, (float, np.floating)) else vv for kk, vv in v.items() if kk != 'history'}
                elif isinstance(v, (float, np.floating)):
                    clean[k] = float(v)
                else:
                    clean[k] = v
            serializable[key] = clean

    with open(os.path.join(RESULTS_DIR, "results.json"), 'w') as f:
        json.dump(serializable, f, indent=2)
    print("Saved: results.json")


def main():
    print("="*60)
    print("PROYECTO FINAL: Inspección Industrial mediante Deep Learning")
    print("Dataset: Casting Product Image Data for Quality Inspection")
    print("="*60)

    train_ds, val_ds = load_train_val()
    test_ds = load_data('test')

    class_names = sorted(os.listdir(os.path.join(DATA_DIR, "train")))
    class_names = [c for c in class_names if not c.startswith('.')]
    print(f"Clases: {class_names}")

    train_norm = normalize(train_ds)
    val_norm = normalize(val_ds)
    test_norm = normalize(test_ds)

    all_results = {}

    all_results['mlp'] = phase1_mlp(train_norm, val_norm, test_norm, class_names)

    all_results['dropout'] = phase2_dropout(train_norm, val_norm, test_norm, class_names)

    _, all_results['cnn'] = phase3_cnn(train_norm, val_norm, test_norm, class_names)

    _, all_results['augmentation'] = phase4_augmentation(
        normalize(train_ds), val_norm, test_norm, class_names
    )

    final_model, all_results['transfer_learning'] = phase5_transfer_learning(
        train_ds, val_ds, test_ds, class_names
    )

    plot_model_comparison(all_results)
    save_results_json(all_results)

    print("\n" + "="*60)
    print("ENTRENAMIENTO COMPLETO")
    print("="*60)
    print(f"Modelo final: models/final_model.keras")
    print(f"Resultados: results/")
    print(f"Gráficas generadas en results/")


if __name__ == "__main__":
    main()
