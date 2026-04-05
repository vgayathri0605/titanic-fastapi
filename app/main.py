from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

# ── Input Schema ──────────────────────────────────────────
class PassengerInput(BaseModel):
    Pclass: int        # Ticket class: 1, 2 or 3
    Sex: str           # "male" or "female"
    Age: float         # Passenger age
    SibSp: int         # No. of siblings/spouses aboard
    Parch: int         # No. of parents/children aboard
    Fare: float        # Ticket fare
    Embarked: str      # Port: "S", "C" or "Q"

# ── Output Schema ─────────────────────────────────────────
class PredictionOutput(BaseModel):
    prediction: int    # 0 or 1
    survived: str      # "Yes" or "No"
    probability: float # confidence score

# ── Create FastAPI App ────────────────────────────────────
app = FastAPI(
    title="Titanic Survival Predictor",
    description="ML-powered API to predict Titanic survival",
    version="1.0"
)

# ── Load Model ────────────────────────────────────────────
print("Loading model...")
try:
    model = joblib.load("saved_models/model.pkl")
    print("Model loaded successfully")
except Exception as e:
    model = None
    print(f"Failed to load model: {e}")    

# ── Endpoint 1: Health Check ──────────────────────────────
@app.get("/")
def health_check():
    return {
        "status": "running",
        "model_loaded": model is not None,
        "version": "1.0"
    }

# ── Endpoint 2: Predict ───────────────────────────────────
@app.post("/predict")
def predict(passenger: PassengerInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Convert input to numbers (same as we did in train.py)
    sex = 0 if passenger.Sex.lower() == "male" else 1
    embarked = {"s": 0, "c": 1, "q": 2}.get(passenger.Embarked.lower(), 0)

    # Build input dataframe
    input_data = pd.DataFrame([{
        "Pclass":   passenger.Pclass,
        "Sex":      sex,
        "Age":      passenger.Age,
        "SibSp":    passenger.SibSp,
        "Parch":    passenger.Parch,
        "Fare":     passenger.Fare,
        "Embarked": embarked
    }])

    # Make prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][int(prediction)]

    return PredictionOutput(
        prediction=int(prediction),
        survived="Yes" if prediction == 1 else "No",
        probability=round(float(probability), 4)
    )