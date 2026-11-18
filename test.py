import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay





device=torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

weights=ResNet18_Weights.DEFAULT
model=resnet18(weights=None)


model.fc = nn.Linear(model.fc.in_features, 4)

model.load_state_dict(
    torch.load("brain_tumor_finetuned.pth", map_location=device, weights_only=True)
)

model=model.to(device)
model.eval()



transform=transforms.Compose(
    [
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    ]
)

test_dataset=datasets.ImageFolder(
    root="/Users/abid/Python/brain_tumor_classifier/train_test_images/Testing", 
    transform=transform
)

test_dataloader=DataLoader(
    test_dataset,
    shuffle=False,
    batch_size=64
)


correct = 0
total = 0


all_predictions = []
all_labels = []

with torch.no_grad():
    for images, labels in test_dataloader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        predicted_class = outputs.argmax(dim=1)

        all_predictions.extend(predicted_class.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

# Test accuracy
correct = sum(
    pred == actual
    for pred, actual in zip(all_predictions, all_labels)
)

accuracy = 100 * correct / len(all_labels)
print(f"Test Accuracy: {accuracy:.2f}%")

# Classification report
print("\nClassification Report:")
print(classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(test_dataset.classes))),
    target_names=test_dataset.classes,
    zero_division=0
))



ConfusionMatrixDisplay.from_predictions(
    all_labels,
    all_predictions,
    display_labels=test_dataset.classes,
    cmap="Blues"
)

plt.title("Brain Tumor Classification - Confusion Matrix")
plt.show()