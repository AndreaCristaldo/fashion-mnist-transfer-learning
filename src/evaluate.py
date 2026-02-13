import tensorflow as tf
import numpy as np
from src.config import Config
from src.data import load_fashion_mnist_flat

CLASS_NAMES = [
    "T-shirt/top","Trouser","Pullover","Dress","Coat",
    "Sandal","Shirt","Sneaker","Bag","Ankle boot"
]

def main():
    cfg = Config()
    x_train, y_train, x_test, y_test = load_fashion_mnist_flat()

    model = tf.keras.models.load_model(cfg.stage2_dir / "classifier.keras")
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss={loss:.4f} | Test acc={acc:.4f}")

    probs = model.predict(x_test[:10], verbose=0)
    preds = probs.argmax(axis=1)

    for i in range(10):
        print(i, "pred:", CLASS_NAMES[preds[i]], "| true:", CLASS_NAMES[int(y_test[i])])

if __name__ == "__main__":
    main()