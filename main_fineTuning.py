
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision.models import resnet18
from torchvision import transforms, datasets


#Choosing mps gpu if available since it is faster than normal cpu
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

# Load the previously trained MRI model
model = resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 4)

model.load_state_dict(
    torch.load(
        "brain_tumor_model.pth",
        map_location=device,
        weights_only=True
    )
)

# Freeze all parameters
for parameter in model.parameters():
    parameter.requires_grad = False

# Unfreeze layer4
for parameter in model.layer4.parameters():
    parameter.requires_grad = True

# Unfreeze the final classification layer
for parameter in model.fc.parameters():
    parameter.requires_grad = True

model = model.to(device)

loss_func = nn.CrossEntropyLoss()


#since we unfreezed layer 4 and final layer, now we train both with images
optimizer = torch.optim.Adam(
    list(model.layer4.parameters()) + list(model.fc.parameters()),
    lr=0.0001
)


# Transform
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


#accessing training images for training
train_dataset = datasets.ImageFolder(
    root="/Users/abid/Python/brain_tumor_classifier/train_test_images/Training",
    transform=transform
)

train_split, val_split = random_split(
    train_dataset,
    [0.8, 0.2]
)

train_dataloader = DataLoader(
    train_split,
    shuffle=True,
    batch_size=64
)

val_dataloader = DataLoader(
    val_split,
    shuffle=False,
    batch_size=64
)


#Higher epochs dont always find the lowest value for loss, so we decide that if the higher epochs keep giving-
#higher losses than the previous ones, then we will stop the process and choose the lowest loss´s epoch.
best_val_loss = float("inf")
patience = 5
epochs_without_improvement = 0



#Layer 4 and final layer get trained here
for epoch in range(30):

    model.train()

   
    model.conv1.eval()
    model.bn1.eval()
    model.layer1.eval()
    model.layer2.eval()
    model.layer3.eval()

    total_loss = 0

    for images, label in train_dataloader:
        images = images.to(device)
        label = label.to(device)

        train = model(images)
        loss = loss_func(train, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    batch_avg_loss = total_loss / len(train_dataloader)

    print(
        f"Epoch {epoch + 1} - "
        f"Training loss: {batch_avg_loss:.4f}"
    )

    # Validation
    model.eval()

    total_loss2 = 0

    with torch.no_grad():
        for img, lbl in val_dataloader:
            img = img.to(device)
            lbl = lbl.to(device)

            predic = model(img)
            val_loss = loss_func(predic, lbl)

            total_loss2 += val_loss.item()

    batch_loss = total_loss2 / len(val_dataloader)

    print(f"Validation loss: {batch_loss:.4f}")

    if batch_loss < best_val_loss:
        best_val_loss = batch_loss
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            "brain_tumor_finetuned.pth"
        )

        print("Best fine-tuned model saved!")

    else:
        epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping triggered.")
            break


print("Fine-tuning finished.")
print(f"Best validation loss: {best_val_loss:.4f}")
