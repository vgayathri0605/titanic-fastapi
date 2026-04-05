import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

# ── 1. Load Data ──────────────────────────────────────────
print("Loading Titanic dataset...")
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
print(f"Dataset loaded. Shape: {df.shape}")
print(df.head())

# ── 2. Preprocess Data ────────────────────────────────────
print("\nPreprocessing data...")

# Keep only the columns we need
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
target = "Survived"

df = df[features + [target]]

# Fill missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Fare"].fillna(df["Fare"].median(), inplace=True)

# Encode categorical columns (text → numbers)
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

print("Missing values after cleaning:")
print(df.isnull().sum())
print(f"\nData shape: {df.shape}")

# ── 3. Split Data ─────────────────────────────────────────
print("\nSplitting data...")
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")

# ── 4. Train Model ────────────────────────────────────────
print("\nTraining model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ── 5. Evaluate Model ─────────────────────────────────────
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy:.4f}")

# ── 6. Save Model ─────────────────────────────────────────
print("\nSaving model...")
os.makedirs("saved_models", exist_ok=True)
joblib.dump(model, "saved_models/model.pkl")
print("Model saved to saved_models/model.pkl")