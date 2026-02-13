import tensorflow as tf

def load_fashion_mnist_flat():
    """
    Devuelve:
      x_train, y_train, x_test, y_test
    x_*: float32 en [0,1] con shape (N, 784)
    y_*: int64 con shape (N,)
    """
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

    x_train = x_train.reshape(-1, 784).astype("float32") / 255.0
    x_test  = x_test.reshape(-1, 784).astype("float32") / 255.0

    return x_train, y_train, x_test, y_test

def make_tfds(x, y=None, batch_size=256, training=True):
    if y is None:
        ds = tf.data.Dataset.from_tensor_slices(x)
    else:
        ds = tf.data.Dataset.from_tensor_slices((x, y))

    if training:
        ds = ds.shuffle(min(len(x), 10000), reshuffle_each_iteration=True)

    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)