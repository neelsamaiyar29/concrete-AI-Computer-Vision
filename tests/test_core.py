from io import BytesIO
import numpy as np
import pytest
from PIL import Image
from src.preprocessing import load_rgb, preprocess_image
from src.metrics import calculate_metrics
from src.data_loader import inspect_dataset, split_files
from src.predict import load_model
from src.predict import predict_image
from src.model import build_model


def sample_image(mode="L"):
    image=Image.new(mode,(31,17),128)
    buffer=BytesIO(); image.save(buffer,format="PNG"); buffer.seek(0)
    return buffer


def test_rgb_and_preprocessing():
    rgb=load_rgb(sample_image())
    assert rgb.mode=="RGB"
    array=preprocess_image(sample_image(),224)
    assert array.shape==(224,224,3) and array.dtype==np.float32
    assert np.isfinite(array).all() and -1 <= array.min() <= array.max() <= 1


def test_corrupt_image_errors():
    with pytest.raises(ValueError): preprocess_image(BytesIO(b"not an image"))


def test_metric_definitions():
    metrics=calculate_metrics([0,0,1,1],[.1,.8,.2,.9],.5)
    assert (metrics["tn"],metrics["fp"],metrics["fn"],metrics["tp"])==(1,1,1,1)
    assert metrics["specificity"]==.5 and metrics["recall"]==.5


def test_prediction_threshold_logic():
    class FixedModel:
        def predict(self, batch, verbose=0): return np.array([[.7]])
    result=predict_image(FixedModel(),sample_image(),threshold=.6)
    assert result["class"]=="Crack Detected" and result["crack_probability"]==pytest.approx(.7)
    result=predict_image(FixedModel(),sample_image(),threshold=.8)
    assert result["class"]=="No Crack Detected"


def test_model_shapes_without_pretrained_download():
    import tensorflow as tf
    model,_=build_model(weights=None)
    output=model(tf.zeros((1,224,224,3)),training=False)
    assert tuple(model.input_shape)==(None,224,224,3)
    assert tuple(output.shape)==(1,1)


def test_missing_dataset_and_model(tmp_path):
    with pytest.raises(FileNotFoundError): inspect_dataset(tmp_path/"missing")
    with pytest.raises(FileNotFoundError): load_model(tmp_path/"absent.keras")


def test_split_keeps_exact_duplicates_together(tmp_path):
    raw=tmp_path/"raw"
    for label,offset in (("no_crack",0),("crack",100)):
        (raw/label).mkdir(parents=True)
        for i in range(10): Image.new("RGB",(4,4),(i*10+offset,0,0)).save(raw/label/f"{i}.png")
    (raw/"no_crack"/"0.png").replace(raw/"no_crack"/"copy.png")
    Image.new("RGB",(4,4),(0,0,0)).save(raw/"no_crack"/"0.png")
    counts=split_files(raw,tmp_path/"out",seed=7)
    assert counts["train"]["crack"]+counts["val"]["crack"]+counts["test"]["crack"]==10
    assigned=[split for split in ("train","val","test") if (tmp_path/"out"/split/"no_crack"/"0.png").exists()]
    assert len(assigned)==1 and (tmp_path/"out"/assigned[0]/"no_crack"/"copy.png").exists()
