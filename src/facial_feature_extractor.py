import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import timm

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image transformations (same as training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

# Dataset path (use TEST data for features)
test_path = "datasets/facial/archive (1)/test"
test_data = datasets.ImageFolder(test_path, transform=transform)
test_loader = DataLoader(test_data, batch_size=8, shuffle=False)

# Load ViT model architecture
model = timm.create_model(
    "vit_tiny_patch16_224",
    pretrained=False,
    num_classes=len(test_data.classes)
)

# Load trained weights
model.load_state_dict(torch.load("facial_vit_model.pth", map_location=device))
model = model.to(device)
model.eval()

# Extract features
all_features = []

with torch.no_grad():
    for images, _ in test_loader:
        images = images.to(device)

        # Extract features BEFORE classification head
        features = model.forward_features(images)

        all_features.append(features.cpu())

# Combine all features
all_features = torch.cat(all_features, dim=0)

# Save features for fusion
torch.save(all_features, "facial_features.pt")

print("Facial features extracted and saved successfully")
print("Feature shape:", all_features.shape)