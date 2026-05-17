import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

import torch
import torch.nn as nn
import torch.optim as optim

# =========================
# LOAD DATASET
# =========================

columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]

df = pd.read_csv("diabetes.csv", header=None, names=columns)

# =========================
# HANDLE MISSING VALUES
# =========================

medical_cols = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

df[medical_cols] = df[medical_cols].replace(0, np.nan)
df[medical_cols] = df[medical_cols].fillna(df[medical_cols].median())

print(df.head())

# =========================
# SPLIT FEATURES & TARGET
# =========================

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# FEATURE SCALING
# =========================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# =========================
# CONVERT TO PYTORCH TENSORS
# =========================

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)

y_train_tensor = torch.tensor(
    y_train.values,
    dtype=torch.float32
).view(-1, 1)

X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)

y_test_tensor = torch.tensor(
    y_test.values,
    dtype=torch.float32
).view(-1, 1)

# =========================
# BUILD MODEL
# =========================

class DiabetesModel(nn.Module):

    def __init__(self):
        super(DiabetesModel, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(X_train.shape[1], 12),
            nn.ReLU(),

            nn.Linear(12, 8),
            nn.ReLU(),

            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)

model = DiabetesModel()

print(model)

# =========================
# LOSS FUNCTION & OPTIMIZER
# =========================

criterion = nn.BCELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# =========================
# TRAIN MODEL
# =========================

epochs = 150

train_losses = []

for epoch in range(epochs):

    model.train()

    outputs = model(X_train_tensor)

    loss = criterion(outputs, y_train_tensor)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    train_losses.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch+1}/{epochs}], "
            f"Loss: {loss.item():.4f}"
        )

# =========================
# PLOT TRAINING LOSS
# =========================

plt.figure(figsize=(8, 5))

plt.plot(train_losses)

plt.title("Training Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.show()

# =========================
# EVALUATE MODEL
# =========================

model.eval()

with torch.no_grad():

    y_pred_prob = model(X_test_tensor)

    y_pred = (y_pred_prob >= 0.5).float()

y_pred_numpy = y_pred.numpy()

accuracy = accuracy_score(y_test, y_pred_numpy)

print(f"\nTest Accuracy: {accuracy:.4f}")

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred_numpy))

print("\nClassification Report:")

print(classification_report(y_test, y_pred_numpy))

# =========================
# ROC-AUC SCORE
# =========================

roc_auc = roc_auc_score(
    y_test,
    y_pred_prob.numpy()
)

print(f"\nROC-AUC Score: {roc_auc:.4f}")

# =========================
# SAVE MODEL
# =========================

torch.save(
    model.state_dict(),
    "diabetes_model.pth"
)

print("\nModel saved as diabetes_model.pth")