import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset,random_split
from torchvision.models import resnet18, ResNet18_Weights
from torchvision import transforms ,datasets


device= torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)



weights= ResNet18_Weights.DEFAULT
model= resnet18(weights=weights)
model.eval()

for parameters in model.parameters():
    parameters.requires_grad=False

model.fc=nn.Linear(model.fc.in_features, 4)


model=model.to(device)
loss_func=nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(model.fc.parameters(), 0.001)


#Transform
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


train_dataset=datasets.ImageFolder(
    root="/Users/abid/Python/brain_tumor_classifier/train_test_images/Training",
    transform=transform
)

train_split, val_split = random_split(
    train_dataset,
    [0.8, 0.2]
)

train_dataloader=DataLoader(
    train_split,
    shuffle=True,
    batch_size=64,

)

val_dataloader=DataLoader(
    val_split,
    shuffle=False,
    batch_size=64
)

batch_avg_loss=0


#we will find which epoch has the best_val_value through these
best_val_loss=float("inf")
patience=5
epochs_without_improvement=0


for epoch in range(30):
    model.eval()
    total_loss=0

    for images, label in train_dataloader:
        images=images.to(device)
        label=label.to(device)

        train=model(images)

        loss=loss_func(train, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss+=loss.item()

    batch_avg_loss=total_loss/len(train_dataloader)
    print(f"training loss: {batch_avg_loss:.4f}")

    batch_loss=0
    total_loss2=0
    with torch.no_grad():

        for img,lbl in val_dataloader:
            img=img.to(device)
            lbl=lbl.to(device)

            predic=model(img)
            val_loss=loss_func(predic, lbl)

            total_loss2+=val_loss.item()

        batch_loss=total_loss2/len(val_dataloader)

        print(f"validation_loss: {batch_loss:.4f}")

        if batch_loss<best_val_loss:
                best_val_loss=batch_loss
                epochs_without_improvement=0
        
                torch.save(model.state_dict(), "best_ecg_cnn.pth")
        elif batch_loss>best_val_loss:
                epochs_without_improvement+=1
                if epochs_without_improvement>=5:
                    break


torch.save(model.state_dict(), "brain_tumor_model.pth")


