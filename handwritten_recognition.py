# ======================================
# HANDWRITTEN DIGIT RECOGNITION USING CNN
# ======================================

import argparse
import os
import random
import logging

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


def set_seed(seed=42):
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def configure_gpu():
    """Try to enable memory growth for GPUs to avoid OOM errors."""
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logging.info(f"Enabled memory growth for {len(gpus)} GPU(s).")
        except Exception as e:
            logging.warning("Could not set GPU memory growth: %s", e)


def load_and_preprocess():
    # --------------------------
    # 1. LOAD DATASET
    # --------------------------
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    # --------------------------
    # 2. PREPROCESS DATA
    # --------------------------
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0

    # Reshape for CNN
    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test = X_test.reshape(-1, 28, 28, 1)

    # One-hot encode labels
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    return X_train, y_train, X_test, y_test


def build_model():
    # --------------------------
    # 3. BUILD CNN MODEL (use Input to avoid warnings)
    # --------------------------
    model = Sequential([
        Input(shape=(28, 28, 1)),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(10, activation='softmax')
    ])

    # --------------------------
    # 4. COMPILE MODEL
    # --------------------------
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def plot_and_save_history(history, out_dir, show=False):
    plt.figure(figsize=(6, 4))
    plt.plot(history.history['accuracy'], label="Train Accuracy")
    plt.plot(history.history['val_accuracy'], label="Validation Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy")
    plt.legend()

    path = os.path.join(out_dir, 'accuracy.png')
    plt.tight_layout()
    plt.savefig(path)
    logging.info(f"Saved accuracy plot to {path}")
    if show:
        plt.show()
    plt.close()


def save_test_image(X_test, index, out_dir, show=False):
    plt.figure(figsize=(3, 3))
    plt.imshow(X_test[index].reshape(28, 28), cmap="gray")
    plt.title("Testing Image")
    path = os.path.join(out_dir, 'test_image.png')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(path)
    logging.info(f"Saved test image to {path}")
    if show:
        plt.show()
    plt.close()


def main(epochs, batch_size, show_plots, out_dir):
    set_seed()
    configure_gpu()

    X_train, y_train, X_test, y_test = load_and_preprocess()

    model = build_model()
    model.summary()

    # --------------------------
    # 5. TRAIN MODEL
    # --------------------------
    logging.info("Training model...")
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test)
    )

    # --------------------------
    # 6. EVALUATE MODEL
    # --------------------------
    test_loss, test_accuracy = model.evaluate(X_test, y_test)
    logging.info(f"Test Accuracy: {test_accuracy:.4f}")

    # Save model (use native Keras format)
    model_path = os.path.join(out_dir, 'mnist_cnn.keras')
    model.save(model_path)
    logging.info(f"Saved trained model to {model_path}")

    # --------------------------
    # 7. PLOT AND SAVE ACCURACY GRAPH
    # --------------------------
    plot_and_save_history(history, out_dir, show=show_plots)

    # --------------------------
    # 8. TEST WITH SAMPLE IMAGE
    # --------------------------
    index = np.random.randint(0, X_test.shape[0])
    save_test_image(X_test, index, out_dir, show=show_plots)

    prediction = model.predict(X_test[index].reshape(1, 28, 28, 1))
    logging.info(f"Predicted Digit: {np.argmax(prediction)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a CNN on MNIST')
    parser.add_argument('--epochs', type=int, default=5, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--show', action='store_true', help='Show plots interactively')
    parser.add_argument('--out-dir', type=str, default='artifacts', help='Output directory for plots and model')

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    main(epochs=args.epochs, batch_size=args.batch_size, show_plots=args.show, out_dir=args.out_dir)
