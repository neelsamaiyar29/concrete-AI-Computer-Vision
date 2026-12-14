# Deep Learning Viva Study Guide

## Core concepts

- **CNN:** A neural network that learns spatially local patterns with shared filters. Early layers often respond to edges and textures; deeper layers combine these into more complex patterns.
- **Convolution:** A learned kernel slides over an image and computes weighted sums, producing a feature map. Weight sharing reduces parameters compared with dense connections.
- **Pooling:** Spatial downsampling, often by taking a local maximum. It reduces computation and gives some tolerance to small shifts. This classifier uses global average pooling to summarize each feature channel.
- **Activation:** ReLU adds nonlinearity in the backbone; sigmoid maps the final scalar logit to a value in [0,1] interpreted as crack probability under the learned model.
- **Transfer learning:** Reusing ImageNet-trained MobileNetV2 visual features. First train a new binary head with the backbone frozen; optionally unfreeze upper layers and continue with a lower learning rate.
- **Binary cross-entropy:** For label `y∈{0,1}` and predicted probability `p`, loss is `−y log(p) − (1−y) log(1−p)`. Confident wrong predictions receive a large penalty.
- **Adam:** An adaptive optimizer that uses moving estimates of the gradient and squared gradient to scale parameter updates.
- **Dropout and overfitting:** Dropout randomly masks activations during training. Overfitting occurs when training performance improves while validation performance degrades; augmentation, dropout, early stopping, and more representative data can help.
- **Learning curves:** Training and validation metrics by epoch. A widening train/validation gap can indicate overfitting; both curves remaining poor may indicate underfitting or optimization trouble.
- **Confusion matrix:** TN = correctly identified no-crack; TP = correctly identified crack; FP = false alarm; FN = missed crack. In a screening use, investigate FN carefully.
- **Precision:** `TP/(TP+FP)`, fraction of crack alerts that are correct. **Recall/sensitivity:** `TP/(TP+FN)`, fraction of actual cracks detected. **Specificity:** `TN/(TN+FP)`. **F1:** harmonic mean of precision and recall.
- **ROC-AUC:** Area under true-positive rate versus false-positive rate across thresholds. It measures ranking discrimination, not calibration or performance at one chosen threshold.
- **Grad-CAM:** Weights convolutional feature maps by gradients of a target score, then combines them into a coarse heatmap. It is approximate attribution, not proof that the highlighted pixels contain a physical crack.

## Demonstration script

1. Explain the two labels and the Mendeley source; show dataset counts and integrity warnings.
2. Show the 70/15/15 split and explain the exact-duplicate limitation.
3. Describe frozen MobileNetV2, the binary head, augmentation, and validation checkpointing.
4. Train only if real data and adequate compute are available; show callback-produced metrics.
5. Evaluate once on the isolated test split. Point out recall and false negatives before accuracy.
6. Upload an image, adjust threshold, inspect probability and Grad-CAM, and export a batch CSV.
7. Close with limitations: patch distribution, possible source correlations, and no safety certification.

## Likely viva questions

1. **Why use MobileNetV2?** It provides ImageNet visual features with a relatively efficient depthwise-separable architecture; suitability still needs measured comparison.
2. **Why freeze the backbone first?** The new head can learn without immediately disturbing useful pretrained features.
3. **What does preprocessing do?** Converts RGB pixels to the [-1,1] range expected by MobileNetV2.
4. **Why stratify splits?** To keep class proportions similar across train, validation, and test partitions.
5. **What is data leakage?** Information from validation/test influencing training or model choices, inflating apparent generalization.
6. **Why group duplicates?** Identical images in different partitions can make evaluation artificially easy.
7. **Why is recall relevant?** Low recall means more real cracks are missed; infrastructure screening should examine false negatives.
8. **Why not always lower the threshold?** It may raise recall while producing more false positives; choose using validation data and operational costs.
9. **What is validation data for?** Selecting checkpoints and settings without using the final test set.
10. **What does the test set measure?** A final estimate on held-out examples, subject to representativeness and leakage limitations.
11. **What does dropout do?** Randomly disables activations during training to reduce co-adaptation and overfitting.
12. **What is early stopping?** Stops when validation loss stops improving and restores the best observed weights.
13. **What does ROC-AUC tell you?** How well scores rank positives above negatives over thresholds; not a single-threshold metric.
14. **What does Grad-CAM show?** Approximate spatial evidence associated with a model score; it is not a physical crack detector or causal proof.
15. **Can probability represent crack severity?** No. The model is trained for image-level classification, not crack geometry or structural risk.
16. **Why use data augmentation?** To expose training to modest image variation and reduce memorization; validation/test remain unchanged.
17. **Why fine-tune with a lower learning rate?** To make smaller changes to pretrained filters and reduce catastrophic disruption.
18. **What if training and validation accuracy are both low?** Check labels, preprocessing, learning rate, class balance, and model capacity; this can indicate underfitting or a pipeline fault.
