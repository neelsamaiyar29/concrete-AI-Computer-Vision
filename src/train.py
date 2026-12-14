"""Reproducible two-stage MobileNetV2 training CLI."""
import argparse
import json
import random
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def train(dataset_dir="data", image_size=224, batch_size=32, epochs=15, learning_rate=1e-4,
          fine_tune_epochs=0, dropout=0.3, seed=42, model_path="models/best_model.keras",
          progress_callback=None):
    base = Path(dataset_dir)
    if not (base / "train").is_dir():
        raise FileNotFoundError(f"Missing {base}/train. Prepare stratified splits using the Dataset Explorer or src.data_loader.split_files().")
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Install project dependencies before training (TensorFlow required).") from exc
    from src.data_loader import CLASSES
    from src.model import build_model
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    for split in ("train", "val"):
        for label in CLASSES:
            if not (base / split / label).is_dir():
                raise FileNotFoundError(f"Missing {base / split / label}; expected train and val folders for both classes.")
    kwargs = dict(image_size=(image_size, image_size), batch_size=batch_size,
                  label_mode="binary", class_names=list(CLASSES), seed=seed)
    train_ds = tf.keras.utils.image_dataset_from_directory(base / "train", shuffle=True, **kwargs)
    val_ds = tf.keras.utils.image_dataset_from_directory(base / "val", shuffle=False, **kwargs)
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(lambda x, y: (tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(x, tf.float32)), y), num_parallel_calls=autotune).prefetch(autotune)
    val_ds = val_ds.map(lambda x, y: (tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(x, tf.float32)), y), num_parallel_calls=autotune).prefetch(autotune)
    model, backbone = build_model(image_size, dropout)
    model.optimizer.learning_rate.assign(learning_rate)
    destination = ROOT / model_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    class StreamlitProgress(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if progress_callback:
                progress_callback(epoch + 1, logs or {}, self.model.optimizer.learning_rate.numpy())

    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                 tf.keras.callbacks.ModelCheckpoint(str(destination), monitor="val_loss", save_best_only=True),
                 tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.3, patience=2, min_lr=1e-7),
                 tf.keras.callbacks.CSVLogger(ROOT / "logs/training_history.csv"), StreamlitProgress()]
    history1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    history = dict(history1.history)
    completed = len(history1.epoch)
    if fine_tune_epochs:
        backbone.trainable = True
        for layer in backbone.layers[:-30]:
            layer.trainable = False
        model.compile(optimizer=tf.keras.optimizers.legacy.Adam(learning_rate / 10), loss="binary_crossentropy",
                      metrics=["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")])
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs,
                       callbacks=callbacks, initial_epoch=completed)
        for key, values in h2.history.items(): history.setdefault(key, []).extend(values)
    history = {key: [float(value) for value in values] for key, values in history.items()}
    (ROOT / "logs/training_summary.json").write_text(json.dumps({"epochs_completed": len(history.get("loss", [])), "best_checkpoint": str(destination), "history": history}, indent=2))
    _plot_history(history, ROOT / "results")
    return history


def _plot_history(history, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for metric, title in (("accuracy", "Accuracy"), ("loss", "Loss"), ("precision", "Precision"), ("recall", "Recall")):
        if metric not in history:
            continue
        fig, ax = plt.subplots()
        ax.plot(history[metric], label="train")
        if "val_" + metric in history: ax.plot(history["val_" + metric], label="validation")
        ax.set(title=title, xlabel="Epoch", ylabel=title); ax.legend(); fig.tight_layout()
        fig.savefig(output / f"{metric}_curve.png"); plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--fine-tune-epochs", type=int, default=0)
    args = parser.parse_args()
    train(dataset_dir=args.dataset, epochs=args.epochs, fine_tune_epochs=args.fine_tune_epochs)
