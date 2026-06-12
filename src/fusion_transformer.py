import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# =============================
# LOAD FEATURES
# =============================

survey_feat = torch.load("D:/CareNet/survey_features.pt")
facial_feat = torch.load("D:/CareNet/facial_features.pt")
routine_feat = torch.load("D:/CareNet/routine_features.pt")

survey_feat = survey_feat.view(survey_feat.size(0), -1)
facial_feat = facial_feat.view(facial_feat.size(0), -1)
routine_feat = routine_feat.view(routine_feat.size(0), -1)

min_len = min(len(survey_feat), len(facial_feat), len(routine_feat))

survey_feat = survey_feat[:min_len]
facial_feat = facial_feat[:min_len]
routine_feat = routine_feat[:min_len]

# =============================
# INPUT FEATURES
# =============================

X = torch.cat([survey_feat, facial_feat, routine_feat], dim=1)

# =============================
# TRUE FUSION LABEL (FIXED)
# =============================

facial_score = torch.sigmoid(facial_feat.mean(dim=1, keepdim=True))

y = (
    0.40 * survey_feat +
    0.35 * routine_feat +
    0.25 * facial_score
)

y = (y > 0.5).float()

# =============================
# TRAIN TEST SPLIT
# =============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =============================
# FUSION MODEL
# =============================

class FusionTransformer(nn.Module):
    def __init__(self,input_dim):
        super().__init__()
        self.fc1=nn.Linear(input_dim,128)
        self.fc2=nn.Linear(128,64)
        self.fc3=nn.Linear(64,1)
        self.relu=nn.ReLU()
        self.sigmoid=nn.Sigmoid()

    def forward(self,x):
        x=self.relu(self.fc1(x))
        x=self.relu(self.fc2(x))
        return self.sigmoid(self.fc3(x))

model=FusionTransformer(X_train.shape[1])

criterion=nn.BCELoss()
optimizer=torch.optim.Adam(model.parameters(),lr=0.001)

# =============================
# TRAIN
# =============================

epochs=25

for epoch in range(epochs):
    optimizer.zero_grad()
    out=model(X_train).squeeze()
    loss=criterion(out,y_train.squeeze())
    loss.backward()
    optimizer.step()

    if (epoch+1)%5==0:
        print(f"Epoch {epoch+1}/{epochs} | Loss:{loss.item():.4f}")

# =============================
# EVALUATE
# =============================

with torch.no_grad():
    preds=model(X_test).squeeze()
    preds=(preds>0.5).int()
    acc=accuracy_score(y_test,preds)

print("\n====================")
print("FINAL FUSION RESULT")
print("Accuracy:",acc)
print("====================")

torch.save(model.state_dict(),"fusion_model1.pth")
print("fusion_model1.pth saved")