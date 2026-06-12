import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import timm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image transformations for ViT
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

# Dataset paths
train_path = "datasets/facial/archive (1)/train"
test_path = "datasets/facial/archive (1)/test"

train_data = datasets.ImageFolder(train_path, transform=transform)
test_data = datasets.ImageFolder(test_path, transform=transform)

train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
test_loader = DataLoader(test_data, batch_size=16, shuffle=False)

# Load pretrained ViT
model = timm.create_model(
    "vit_tiny_patch16_224",
    pretrained=True,
    num_classes=len(train_data.classes)
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Training loop (few epochs for safety)
epochs = 5   # you can increase to 10 later
total_batches = len(train_loader)

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # Progress percentage
        progress = int(((batch_idx + 1) / total_batches) * 100)
        print(f"Epoch {epoch+1}/{epochs} - {progress}% completed", end="\r")

    print(f"\nEpoch {epoch+1} finished | Loss: {running_loss:.4f}")

# Save trained ViT model
torch.save(model.state_dict(), "facial_vit_model.pth")
print("Facial ViT model saved successfully")