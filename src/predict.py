"""Single and batch prediction helpers."""
from pathlib import Path
import time
import numpy as np
from src.preprocessing import preprocess_image


def load_model(model_path="models/best_model.keras"):
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"No trained model at {path}. Train the model before inspection.")
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is unavailable; install requirements.txt.") from exc
    return tf.keras.models.load_model(path)


def predict_image(model, image, threshold=.5, image_size=224):
    started = time.perf_counter()
    tensor = preprocess_image(image, image_size)[None, ...]
    probability = float(np.asarray(model.predict(tensor, verbose=0)).reshape(-1)[0])
    return {"class": "Crack Detected" if probability >= threshold else "No Crack Detected",
            "crack_probability": probability, "threshold": float(threshold),
            "latency_ms": (time.perf_counter() - started) * 1000}


def gradcam(model, image, image_size=224):
    """Compute Grad-CAM for the last spatial layer in the nested MobileNetV2 backbone."""
    import tensorflow as tf
    backbone = next((layer for layer in model.layers if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name.lower()), None)
    if backbone is None:
        raise ValueError("Grad-CAM requires a model containing the MobileNetV2 backbone.")
    conv_layer = next((layer for layer in reversed(backbone.layers) if isinstance(layer, tf.keras.layers.Conv2D)), None)
    if conv_layer is None: raise ValueError("No convolutional layer found for Grad-CAM.")
    probe = tf.keras.Model(backbone.input, [backbone.get_layer(conv_layer.name).output, backbone.output])
    pooling_layer = next((layer for layer in model.layers if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D)), None)
    dropout_layer = next((layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dropout)), None)
    prediction_layer = model.layers[-1]
    if pooling_layer is None or dropout_layer is None:
        raise ValueError("Grad-CAM could not locate the model classification head.")
    x = tf.convert_to_tensor(preprocess_image(image, image_size)[None, ...])
    with tf.GradientTape() as tape:
        activations, features = probe(x, training=False)
        # Reconstruct the classification head after the backbone feature map.
        pooled = pooling_layer(features)
        dropped = dropout_layer(pooled, training=False)
        score = prediction_layer(dropped)[:, 0]
    grads = tape.gradient(score, activations)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.maximum(tf.reduce_sum(weights * activations, axis=-1)[0], 0)
    cam = cam / (tf.reduce_max(cam) + tf.keras.backend.epsilon())
    return cam.numpy()
