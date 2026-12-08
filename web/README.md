---
title: Brain Tumor MRI Classifier
emoji: 🧠
colorFrom: indigo
colorTo: pink
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Classifies brain MRIs into 4 tumor types with Grad-CAM
---

# 🧠 Brain Tumor MRI Classifier with Grad-CAM

This model sorts brain MRI slices into **glioma**, **meningioma**, **pituitary tumor** or **no tumor**.
It is a ResNet-18 trained with transfer learning and then fine-tuned. Heatmaps show which regions
drove each prediction.

The model runs entirely in the visitor's browser with ONNX Runtime Web, so images are never uploaded.

## Disclaimer
This is an educational project and **not a medical device**. Do not use it for diagnosis.
