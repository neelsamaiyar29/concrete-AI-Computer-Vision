# ConcreteGuard AI — Concrete Crack Detection

**ConcreteGuard AI is a computer vision based project** that uses deep learning to classify concrete surface images as **Crack Detected** or **No Crack Detected**. It is built with TensorFlow/Keras and MobileNetV2, with a Streamlit app for image inspection, batch predictions, and model evaluation.

The goal is to demonstrate an end-to-end computer vision workflow: prepare labeled images, train an image classifier, measure its performance, and inspect model predictions. It is intended for learning and preliminary screening. It does not replace a qualified structural inspection or certify that a structure is safe.

## How it works

1. **Input:** a concrete surface image is loaded and resized to 224 × 224 pixels.
2. **Preprocessing:** pixel values are converted to the range expected by MobileNetV2. During training, small image changes such as flips and rotations help the model handle variation.
3. **Feature extraction:** a MobileNetV2 network pretrained on ImageNet extracts visual patterns from the image.
4. **Classification:** a small classification head returns a crack probability. A configurable threshold converts that score into one of the two labels.
5. **Review:** the app displays the prediction and an approximate Grad-CAM heatmap showing image regions that influenced the model. Batch predictions can be downloaded as a CSV.

```text
Concrete image → resize and preprocess → MobileNetV2 → crack probability → prediction and visual explanation
```

## Features

- Streamlit interface for single-image and batch inspection.
- Train and optionally fine-tune a MobileNetV2 transfer-learning model.
- Evaluate a saved model on a held-out test set with accuracy, precision, recall, specificity, F1, ROC-AUC, and confusion counts.
- Approximate Grad-CAM visualizations for model interpretation.
- Dataset explorer for class counts, image formats, dimensions, and exact duplicates.
- Downloadable prediction CSV and preliminary HTML screening report.
- Data preparation, training, evaluation, and inference modules under `src/`.

## Dataset

This project uses the [Concrete Crack Images for Classification dataset (Mendeley Data)](https://data.mendeley.com/datasets/5y9wdsg2zt/2), version 2, licensed under CC BY 4.0. It contains 40,000 labeled 227 × 227 image patches: 20,000 cracked and 20,000 uncracked. The original archive is not included in this repository. Download it from Mendeley and arrange the extracted image folders as described in [`data/README.md`](data/README.md).

The preparation script creates stratified train, validation, and test partitions at approximately 70/15/15 with seed 42. Exact byte-identical images are kept in the same partition. The source dataset does not provide original structure identifiers, and visually similar patches or acquisition conditions may still occur across partitions. This can make measured results more optimistic than performance on new real-world structures.

Expected prepared layout:

```text
data/
├── raw/
│   ├── crack/
│   └── no_crack/
├── train/
│   ├── crack/
│   └── no_crack/
├── val/
│   ├── crack/
│   └── no_crack/
└── test/
    ├── crack/
    └── no_crack/
```

## Model and training approach

The model receives RGB images resized to 224 × 224. MobileNetV2 is initialized with ImageNet weights and used as a feature extractor. Global average pooling, dropout, and a sigmoid output form the classification head. Training uses binary cross-entropy and Adam, with early stopping and validation-loss checkpointing. Optional fine-tuning unfreezes the upper MobileNetV2 layers at a lower learning rate.

Random seeds are set for repeatability, but exact results can vary across hardware and software versions. The saved test results below correspond to the checkpoint and training run in the project report; they are not a guarantee of field performance.

## Results

The included evaluation reports results on 6,012 held-out image patches at a 0.50 decision threshold:

| Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---:|---:|---:|---:|---:|---:|
| 0.9962 | 0.9940 | 0.9983 | 0.9940 | 0.9962 | 0.9996 |

Confusion counts: **TN 2,987 · FP 18 · FN 5 · TP 3,002**. Here, a false negative is a crack image classified as no crack. High patch-level scores should be interpreted cautiously because related patches may cross partitions and image patches do not capture all field conditions. See [`results/evaluation.json`](results/evaluation.json) and the [project report](reports/ConcreteGuard_AI_Project_Report.pdf) for details.

## Setup

Python 3.9–3.11 are supported by the pinned TensorFlow version. Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Apple Silicon, `requirements.txt` includes TensorFlow Metal support. The app and training workflow can also run on CPU, though training will take longer.

## Prepare data, train, evaluate, and launch

1. Download and extract the dataset. Put its two class folders at `data/raw/crack` and `data/raw/no_crack`. Check the labels before mapping folders if the archive uses different names.
2. Validate the images and create data splits:

   ```bash
   python -m src.prepare_data
   ```

3. Train the classifier (optionally set `--fine-tune-epochs` to a positive number):

   ```bash
   python -m src.train --dataset data --epochs 15 --fine-tune-epochs 0
   ```

4. Evaluate the selected model on the test split:

   ```bash
   python -m src.evaluate
   ```

5. Start the web app:

   ```bash
   streamlit run app.py
   ```

Open the local Streamlit URL shown in the terminal. The app's **Image Inspection** page accepts JPG, JPEG, and PNG files. Select one or more images to see predictions, probabilities, and approximate Grad-CAM overlays. The **Model Training** and **Evaluation & Analytics** pages provide controls and saved metrics.

Training creates `models/best_model.keras`, logs under `logs/`, and plots under `results/`. The model weights and image dataset are excluded from Git because they are generated or large files. Train the model locally before using image prediction in a fresh checkout.

## Project structure

```text
app.py                 Streamlit user interface
config/config.yaml     Training and preprocessing defaults
data/README.md         Dataset download and folder instructions
src/                   Data preparation, model, training, evaluation, prediction
models/                Generated model checkpoint (not committed)
results/               Evaluation metrics and generated plots
reports/               Written project report and example visuals
STUDY_GUIDE.md         Short project and viva study notes
tests/                 Core project tests
```

## Limitations and responsible use

- The model performs **image-level classification**. It does not outline crack boundaries, measure crack width or depth, assess severity, or estimate structural risk.
- Grad-CAM is an approximate explanation of model influence, not proof that a highlighted region is a real crack.
- Dataset images are small patches. Lighting, camera quality, surface texture, occlusion, and new environments can change predictions.
- Threshold changes affect missed cracks and false alarms. Predictions should be reviewed by qualified people, especially when a missed crack could matter.
- Do not use this demonstration as a safety certification or as the sole basis for engineering decisions.

## References

- Dataset: [Concrete Crack Images for Classification, Mendeley Data](https://data.mendeley.com/datasets/5y9wdsg2zt/2).
- Sandler et al., [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381), CVPR 2018.
- Selvaraju et al., [Grad-CAM](https://arxiv.org/abs/1610.02391), ICCV 2017.
- [TensorFlow/Keras](https://www.tensorflow.org/) and [Streamlit](https://streamlit.io/).
