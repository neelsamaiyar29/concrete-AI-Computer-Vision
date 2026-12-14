"""Untouched test split evaluation and plot generation."""
from pathlib import Path
import json
import time
import numpy as np


def evaluate(dataset_dir="data", model_path="models/best_model.keras", threshold=.5, image_size=224):
    model_path, base = Path(model_path), Path(dataset_dir)
    if not model_path.is_file(): raise FileNotFoundError(f"No trained model at {model_path}; evaluation is unavailable.")
    import tensorflow as tf
    from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                                 PrecisionRecallDisplay, classification_report)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.metrics import calculate_metrics
    from src.data_loader import CLASSES
    kwargs = dict(image_size=(image_size, image_size), batch_size=32, label_mode="binary", class_names=list(CLASSES), shuffle=False)
    ds = tf.keras.utils.image_dataset_from_directory(base / "test", **kwargs)
    ds = ds.map(lambda x, y: (tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(x, tf.float32)), y)).prefetch(tf.data.AUTOTUNE)
    model = tf.keras.models.load_model(model_path)
    y_true = np.concatenate([y.numpy().reshape(-1) for _, y in ds]).astype(int)
    probabilities = model.predict(ds, verbose=0).reshape(-1)
    result = calculate_metrics(y_true, probabilities, threshold)
    labels = (probabilities >= threshold).astype(int)
    class_report = classification_report(y_true, labels, labels=[0, 1],
                                        target_names=list(CLASSES), output_dict=True,
                                        zero_division=0)
    result["per_class"] = {name: {metric: float(value) for metric, value in scores.items()}
                           for name, scores in class_report.items() if name in CLASSES}
    result["model_size_bytes"] = model_path.stat().st_size
    sample_batch = next(iter(ds))[0][:1]
    model(sample_batch, training=False)  # warm-up excluded from timing
    repeats = 10
    started = time.perf_counter()
    for _ in range(repeats): model(sample_batch, training=False)
    result["inference_ms_per_image"] = (time.perf_counter() - started) * 1000 / repeats
    out = Path("results"); out.mkdir(exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(y_true, labels, display_labels=CLASSES, cmap="Blues")
    plt.tight_layout(); plt.savefig(out / "confusion_matrix.png"); plt.close()
    if len(np.unique(y_true)) == 2:
        RocCurveDisplay.from_predictions(y_true, probabilities); plt.tight_layout(); plt.savefig(out / "roc_curve.png"); plt.close()
        PrecisionRecallDisplay.from_predictions(y_true, probabilities); plt.tight_layout(); plt.savefig(out / "precision_recall_curve.png"); plt.close()
    (out / "evaluation.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
