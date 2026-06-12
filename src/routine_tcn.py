import torch
import torch.nn as nn
import numpy as np

# -------------------------------------------------
# 1. LOAD HAR ROUTINE DATA (UPDATED PATH)
# -------------------------------------------------

BASE_PATH = "datasets/routine/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset"

X_train = np.loadtxt(f"{BASE_PATH}/train/X_train.txt")
y_train = np.loadtxt(f"{BASE_PATH}/train/y_train.txt")

# Convert to PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)

# Convert activity labels to binary routine score
# (used as routine-behavior proxy for autism screening)
y_train = (y_train > 3).float()

# Add channel dimension for TCN (batch, channels, time)
X_train = X_train.unsqueeze(1)

# -------------------------------------------------
# 2. DEFINE TCN MODEL
# -------------------------------------------------

class TCN(nn.Module):
    def __init__(self):
        super(TCN, self).__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)
        x = self.sigmoid(self.fc(x))
        return x

model = TCN()

# -------------------------------------------------
# 3. TRAIN MODEL
# -------------------------------------------------

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 5

for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = model(X_train).squeeze()
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.4f}")

# -------------------------------------------------
# 4. SAVE MODEL
# -------------------------------------------------

torch.save(model.state_dict(), "routine_model.pth")
print("Routine TCN model saved")

# -------------------------------------------------
# 5. SAVE ROUTINE FEATURES FOR FUSION
# -------------------------------------------------

with torch.no_grad():
    routine_features = model(X_train)

torch.save(routine_features, "routine_features.pt")
print("Routine features saved")
print("Routine feature shape:", routine_features.shape)