"""MobileNetV2 transfer-learning model. TensorFlow is imported lazily."""

def build_model(image_size=224, dropout=0.3, weights="imagenet"):
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is unavailable. Install dependencies from requirements.txt.") from exc
    inputs = tf.keras.Input((image_size, image_size, 3), name="rgb_image")
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.04),
        tf.keras.layers.RandomTranslation(0.04, 0.04),
        tf.keras.layers.RandomContrast(0.08),
    ], name="train_augmentation")
    x = augmentation(inputs)
    backbone = tf.keras.applications.MobileNetV2(include_top=False, weights=weights,
                                                  input_shape=(image_size, image_size, 3))
    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="crack_probability")(x)
    model = tf.keras.Model(inputs, outputs, name="ConcreteGuard_MobileNetV2")
    model.compile(optimizer=tf.keras.optimizers.legacy.Adam(), loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.Precision(name="precision"),
                           tf.keras.metrics.Recall(name="recall")])
    return model, backbone
