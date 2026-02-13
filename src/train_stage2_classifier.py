import tensorflow as tf
from tensorflow.keras import callbacks

from src.config import Config
from src.data import load_fashion_mnist_flat, make_tfds
from src.models import build_classifier
from src.utils import set_seed, ensure_dir, save_json

def main():
    cfg = Config()
    set_seed(cfg.seed)
    ensure_dir(cfg.stage2_dir)

    x_train, y_train, x_test, y_test = load_fashion_mnist_flat()

    ds_train = make_tfds(x_train, y_train, batch_size=cfg.clf_batch_size, training=True)
    ds_val   = make_tfds(x_test,  y_test,  batch_size=cfg.clf_batch_size, training=False)

    # Cargar encoder entrenado en etapa 1
    encoder = tf.keras.models.load_model(cfg.stage1_dir / "encoder.keras")

    # Congelar encoder + vector latente (pedido explícito de la consigna)
    encoder.trainable = False

    classifier = build_classifier(encoder, num_classes=cfg.num_classes, dropout=cfg.dropout)

    classifier.compile(
        optimizer=tf.keras.optimizers.Adam(cfg.clf_lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    cbs = [
        callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_accuracy"),
        callbacks.ModelCheckpoint(str(cfg.stage2_dir / "classifier.keras"), save_best_only=True, monitor="val_accuracy"),
        callbacks.CSVLogger(str(cfg.stage2_dir / "history.csv"))
    ]

    classifier.fit(ds_train, validation_data=ds_val, epochs=cfg.clf_epochs, callbacks=cbs)

    val_loss, val_acc = classifier.evaluate(ds_val, verbose=0)

    save_json(cfg.stage2_dir / "metrics.json", {
        "val_loss": float(val_loss),
        "val_accuracy": float(val_acc),
        "encoder_frozen": True
    })

    print(f"OK - Etapa 2 completa: val_acc={val_acc:.4f} | {cfg.stage2_dir}")

if __name__ == "__main__":
    main()