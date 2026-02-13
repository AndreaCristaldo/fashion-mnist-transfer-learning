import tensorflow as tf
from tensorflow.keras import callbacks

from src.config import Config
from src.data import load_fashion_mnist_flat, make_tfds
from src.models import build_autoencoder
from src.utils import set_seed, ensure_dir, save_json

def main():
    cfg = Config()
    set_seed(cfg.seed)
    ensure_dir(cfg.stage1_dir)

    x_train, _, x_test, _ = load_fashion_mnist_flat()

    ds_train = make_tfds(x_train, None, batch_size=cfg.ae_batch_size, training=True)
    ds_val   = make_tfds(x_test,  None, batch_size=cfg.ae_batch_size, training=False)

    autoencoder, encoder, decoder = build_autoencoder(input_dim=cfg.input_dim, latent_dim=cfg.latent_dim)

    autoencoder.compile(
        optimizer=tf.keras.optimizers.Adam(cfg.ae_lr),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.MeanSquaredError(name="mse")]
    )

    cbs = [
        callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_loss"),
        callbacks.ModelCheckpoint(str(cfg.stage1_dir / "autoencoder.keras"), save_best_only=True, monitor="val_loss"),
        callbacks.CSVLogger(str(cfg.stage1_dir / "history.csv"))
    ]

    hist = autoencoder.fit(ds_train, validation_data=ds_val, epochs=cfg.ae_epochs, callbacks=cbs)

    # Guardar encoder/decoder por separado (clave para etapa 2)
    encoder.save(cfg.stage1_dir / "encoder.keras")
    decoder.save(cfg.stage1_dir / "decoder.keras")

    save_json(cfg.stage1_dir / "metrics.json", {
        "best_val_loss": float(min(hist.history["val_loss"])),
        "final_val_loss": float(hist.history["val_loss"][-1]),
        "latent_dim": cfg.latent_dim
    })

    print("OK - Etapa 1 completa:", cfg.stage1_dir)

if __name__ == "__main__":
    main()