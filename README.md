# Titanic Survival Predictor — FastAPI ML API

A machine learning REST API built with FastAPI that predicts 
whether a Titanic passenger would have survived based on 
passenger details.

---

## Tech Stack
- Python 3.14
- FastAPI — web framework for building APIs
- Uvicorn — ASGI server to run FastAPI
- Scikit-learn — machine learning (Random Forest)
- Pydantic — data validation
- Joblib — model serialization
- Pandas — data manipulation
- Postman — API testing

---
## How It Works
train.py runs once
↓
Downloads Titanic dataset
↓
Cleans and preprocesses data
↓
Trains Random Forest model
↓
Saves model as saved_models/model.pkl
↓
FastAPI loads model.pkl on startup
↓
/predict endpoint serves predictions

---

## API Endpoints

### GET /
Health check — confirms server is running and model is loaded.

Response:
```json
{
  "status": "running",
  "model_loaded": true,
  "version": "1.0"
}
```

### POST /predict
Accepts passenger details and returns survival prediction.

Request body:
```json
{
  "Pclass": 3,
  "Sex": "male",
  "Age": 22,
  "SibSp": 1,
  "Parch": 0,
  "Fare": 7.25,
  "Embarked": "S"
}
```

Response:
```json
{
  "prediction": 0,
  "survived": "No",
  "probability": 0.91
}
```

---

## Input Fields

| Field    | Type  | Description                        |
|----------|-------|------------------------------------|
| Pclass   | int   | Ticket class (1=1st, 2=2nd, 3=3rd)|
| Sex      | str   | "male" or "female"                 |
| Age      | float | Passenger age                      |
| SibSp    | int   | No. of siblings/spouses aboard     |
| Parch    | int   | No. of parents/children aboard     |
| Fare     | float | Ticket fare                        |
| Embarked | str   | Port of embarkation (S, C or Q)    |

---

## How To Run

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/titanic-fastapi.git
cd titanic-fastapi
```

### 2. Create and activate virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the model
```bash
python train.py
```

### 5. Start the API server
```bash
uvicorn app.main:app --reload
```

### 6. Test the API
- Health check: http://127.0.0.1:8000
- Swagger UI: http://127.0.0.1:8000/docs
- Postman: POST http://127.0.0.1:8000/predict

---

## Model Performance
- Algorithm: Random Forest (100 trees)
- Train/Test Split: 80/20
- Accuracy: ~83%

---