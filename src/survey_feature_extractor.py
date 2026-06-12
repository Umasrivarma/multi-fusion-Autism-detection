import torch
import torch.nn as nn
import pandas as pd
from scipy.io import arff
from sklearn.preprocessing import LabelEncoder

# Load survey data
file_path = "datasets/survey/autism+screening+adult/Autism-Adult-Data.arff"
data, meta = arff.loadarff(file_path)
df = pd.DataFrame(data)

# Decode bytes to strings
for col in df.columns:
    if df[col].dtype == object:
        df[col] = df[col].str.decode("utf-8")

# Encode categorical values
encoder = LabelEncoder()
for col in df.columns:
    df[col] = encoder.fit_transform(df[col])

X = df.drop("Class/ASD", axis=1).values

# Define SAME model used in training
class TabTransformer(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.sigmoid(self.fc3(x))

# Initialize model
model = TabTransformer(X.shape[1])

# ⚠ IMPORTANT: Load trained weights from survey training
model.load_state_dict(torch.load("survey_model.pth", map_location="cpu"))
model.eval()

# Convert input to tensor
X_tensor = torch.tensor(X, dtype=torch.float32)

# Get survey scores
with torch.no_grad():
    survey_scores = model(X_tensor)

# Save survey output for fusion
torch.save(survey_scores, "survey_features.pt")

print("Survey features saved successfully")
print("Survey feature shape:", survey_scores.shape)