
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18
from PIL import Image
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import numpy as np


device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

model = resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 4)

model.load_state_dict(
    torch.load("brain_tumor_finetuned.pth", map_location=device, weights_only=True)
)

model = model.to(device)
model.eval()

target_layer = [model.layer4[-1]]

cam = GradCAM(
    model=model,
    target_layers=target_layer
)

image_path = "/Users/abid/Python/brain_tumor_classifier/train_test_images/Testing/image.webp"
original_image = Image.open(image_path).convert("RGB")

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

input_tensor = transform(original_image)
input_tensor = input_tensor.unsqueeze(0).to(device)

print(f"Input tensor : {input_tensor.shape}")

class_names = ["glioma", "meningioma", "notumor", "pituitary"]

with torch.no_grad():
    output = model(input_tensor)
    predicted_class = output.argmax(dim=1).item()

print("Prediction:", class_names[predicted_class])

grayscale_cam = cam(
    input_tensor=input_tensor,
    targets=None
)

heatmap = grayscale_cam[0]

rgb_image = np.array(
    original_image.resize((224, 224)),
    dtype=np.float32
) / 255.0

visualization = show_cam_on_image(
    rgb_image,
    heatmap,
    use_rgb=True
)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(rgb_image)
plt.title("Original MRI")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(visualization)
plt.title(f"Grad-CAM: {class_names[predicted_class]}")
plt.axis("off")

plt.tight_layout()
plt.show()
