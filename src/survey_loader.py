import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load ARFF file
file_path = "datasets/survey/autism+screening+adult/Autism-Adult-Data.arff"
data, meta = arff.loadarff(file_path)
df = pd.DataFrame(data)

# Convert byte strings to normal strings
for col in df.columns:
    if df[col].dtype == object:
        df[col] = df[col].str.decode("utf-8")

# Encode categorical columns
encoder = LabelEncoder()
for col in df.columns:
    df[col] = encoder.fit_transform(df[col])

# Separate features and target
X = df.drop("Class/ASD", axis=1)
y = df["Class/ASD"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Survey data prepared successfully")
print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)