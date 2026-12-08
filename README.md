# 🧠 Brain Tumor MRI Classifier

A ResNet-18 that classifies brain MRI slices into **glioma**, **meningioma**, **pituitary tumor** or **no tumor**. Grad-CAM heatmaps show which parts of the scan each prediction is based on.

**[▶ Try the live demo](https://huggingface.co/spaces/Abid-04/brain_tumor_classifier_)**. It runs entirely in your browser, so your image never leaves your device.

![Screenshot of the web demo](docs/screenshot.png)

---

## How it works

The model uses transfer learning from ImageNet and is trained in two stages:

| Stage | Script | Trainable layers | Learning rate |
|---|---|---|---|
| 1. Train the classifier head | `main.py` | new 4-class `fc` layer only | 1e-3 |
| 2. Fine-tune | `main_fineTuning.py` | `layer4` + `fc` | 1e-4 |

- **Preprocessing:** grayscale (3 channels), resized to 224×224, normalized with ImageNet mean and std.
- **Stage 1:** the pretrained ResNet-18 backbone is frozen and only the new output layer is trained.
- **Stage 2:** the last residual block (`layer4`) is unfrozen and trained together with the output layer at a lower learning rate. The frozen layers' BatchNorm stays in eval mode, so its statistics don't drift.
- **Early stopping:** both stages keep the epoch with the lowest validation loss (patience 5, up to 30 epochs). 20% of the training set is held out for validation.

### Explainability with Grad-CAM

[Grad-CAM](https://arxiv.org/abs/1610.02391) uses the gradients of the predicted class with respect to the last convolutional block (`layer4`). This gives a coarse map of the regions that drove the decision. If the warm area sits on the lesion, the model is probably using sensible features. If it sits on the skull or the background, that's a warning sign.

## Results

Evaluated on the held-out test set with `test.py`:

| Metric | Value |
|---|---|
| Test accuracy | 91.00% |

<!-- Paste the classification report and confusion matrix from test.py here -->
![Confusion matrix](docs/confusion_matrix.png)

## Project structure

```
brain_tumor_classifier/
├── main.py                 # Stage 1: train the classifier head
├── main_fineTuning.py      # Stage 2: fine-tune layer4 + fc
├── test.py                 # Accuracy, classification report, confusion matrix
├── grad_cam.py             # Grad-CAM heatmap for a single image
├── web/                    # Web demo (deployed as a Hugging Face Space)
│   ├── index.html
│   ├── model.onnx          # Fine-tuned model, exported to ONNX
│   └── README.md           # Hugging Face Space settings
└── train_test_images/
    ├── Training/           # glioma/ meningioma/ notumor/ pituitary/
    └── Testing/
```

## Run it locally

```bash
pip install torch torchvision scikit-learn matplotlib grad-cam pillow numpy
```

1. **Train the head:** `python main.py` saves `brain_tumor_model.pth`.
2. **Fine-tune:** `python main_fineTuning.py` saves `brain_tumor_finetuned.pth`.
3. **Evaluate:** `python test.py` prints the accuracy and report and shows the confusion matrix.
4. **Explain one image:**
   ```bash
   python grad_cam.py train_test_images/Testing/glioma/some_image.jpg
   ```

The scripts use Apple's MPS GPU when it's available and fall back to the CPU otherwise.

## Web demo

The demo in `web/` is a static page. The fine-tuned model was exported to ONNX and runs in the browser with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), so no server is needed. For ResNet's architecture (global average pooling followed by one linear layer), Grad-CAM works out to the output layer's weights applied to `layer4`'s feature maps. The page computes the heatmap that way, without gradients, and it matches `pytorch_grad_cam`'s output.

## Dataset

Brain MRI images in four classes: glioma, meningioma, pituitary tumor and no tumor. <!-- Add the dataset name and link here -->

## Disclaimer

This is an educational project, **not a medical device**. It only knows four categories and will give an answer for any image, including images that are not brain MRIs.
