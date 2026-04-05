# Titanic FastAPI V9 - Project Notes

## Goal
Build a FastAPI application that loads a trained ML model
and serves predictions via a REST API endpoint.

## Phases
- [ ] Phase 1: Project setup (folder, venv, git, github)
- [ ] Phase 2: Install dependencies, project structure
- [ ] Phase 3: Train and save model as .pkl
- [ ] Phase 4: Build FastAPI app
- [ ] Phase 5: Run server and test
- [ ] Phase 6: Postman testing
- [ ] Phase 7: Final cleanup and push to GitHub

## Phase 1 - Done
- Created folder: titanic-fastapi-v9
- Created virtual environment: venv
- Initialized git
- Created .gitignore

## Phase 2 - ✅ Done
- Installed: fastapi, uvicorn, pydantic, scikit-learn, pandas, numpy, joblib
- Created requirements.txt
- Created project structure (app/, src/, data/, saved_models/)
- train.py created (empty for now)

## Phase 3 - train model
import pandas as pd          # for loading and manipulating data (tables/dataframes)
import numpy as np           # for numerical operations
from sklearn.ensemble import RandomForestClassifier  # the ML model we're using
from sklearn.model_selection import train_test_split # splits data into train/test
from sklearn.metrics import accuracy_score           # measures how good our model is
import joblib                # saves and loads Python objects (our model) as .pkl files
import os                    # lets us create folders and work with file system

url = "https://raw.githubusercontent.com/..."  
# public URL where titanic CSV is hosted

df = pd.read_csv(url)        
# downloads and loads the CSV into a DataFrame (think of it like an Excel table)

print(df.shape)              
# prints (891, 12) meaning 891 rows (passengers), 12 columns

features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
# these are the input columns our model will learn from

target = "Survived"
# this is what we're trying to predict (0 = died, 1 = survived)

df = df[features + [target]]
# keep only the columns we need, drop the rest (PassengerId, Name, Ticket, Cabin)

df["Age"] = df["Age"].fillna(df["Age"].median())
# Age has missing values — fill them with the median age (28.0)
# median is used instead of mean because it's less affected by outliers

df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
# Embarked has 2 missing values — fill with most common port (S)
# mode() returns the most frequent value

df["Fare"] = df["Fare"].fillna(df["Fare"].median())
# Fare has missing values — fill with median fare

df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
# ML models only understand numbers, not text
# so we convert: male → 0, female → 1

df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})
# same here: S → 0, C → 1, Q → 2

X = df[features]
# X = input data (the 7 feature columns)
# think of X as "questions we give the model"

y = df[target]
# y = output data (the Survived column)
# think of y as "answers we want the model to learn"

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# splits data into 80% training, 20% testing
# test_size=0.2 means 20% goes to test set
# random_state=42 means the split is always the same (reproducible)
# X_train → model learns from this (712 rows)
# X_test  → we test the model on this (179 rows) — model has never seen this

model = RandomForestClassifier(n_estimators=100, random_state=42)
# RandomForest = builds 100 decision trees and combines their answers
# n_estimators=100 means 100 trees
# random_state=42 makes results reproducible

model.fit(X_train, y_train)
# THIS is the actual training
# model looks at X_train (passenger data) and y_train (who survived)
# and learns the patterns between them

predictions = model.predict(X_test)
# model makes predictions on the test data it has never seen before

accuracy = accuracy_score(y_test, predictions)
# compares model's predictions vs actual answers
# e.g. 0.8324 means model was right 83.24% of the time

os.makedirs("saved_models", exist_ok=True)
# creates the saved_models/ folder if it doesn't exist
# exist_ok=True means don't throw error if folder already exists

joblib.dump(model, "saved_models/model.pkl")
# saves the entire trained model as a .pkl file (pickle format)
# .pkl = serialized Python object saved to disk
# this is what FastAPI will load to make predictions
Raw CSV data (891 passengers)
        ↓
Keep only 7 useful columns
        ↓
Fill missing values
        ↓
Convert text to numbers
        ↓
Split 80% train / 20% test
        ↓
Train RandomForest model
        ↓
Check accuracy
        ↓
Save model as model.pkl ✅