"""Image decoding and MobileNetV2-compatible preprocessing."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps


def load_rgb(source):
    """Load a path or file-like object as a detached RGB PIL image."""
    try:
        # Streamlit's upload view may already decode the upload for display
        # and pass that PIL image into prediction instead of the file object.
        if isinstance(source, Image.Image):
            return ImageOps.exif_transpose(source).convert("RGB").copy()
        with Image.open(source) as image:
            return ImageOps.exif_transpose(image).convert("RGB").copy()
    except Exception as exc:
        raise ValueError(f"Could not read a valid image: {exc}") from exc


def preprocess_image(source, image_size=224):
    """Return float32 HWC pixels scaled to [-1, 1], matching MobileNetV2."""
    image = load_rgb(source).resize((image_size, image_size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32)
    array = array / 127.5 - 1.0
    if array.shape != (image_size, image_size, 3) or not np.isfinite(array).all():
        raise ValueError("Preprocessed image has invalid dimensions or values.")
    return array
