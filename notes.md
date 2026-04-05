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

## Phase 3 - download data,train model,save it in pickel.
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

## Phase 4 - ✅ Done
PassengerInput — this defines exactly what data the API expects to receive. If someone sends wrong data (e.g. text instead of a number for Age), FastAPI automatically rejects it and returns an error. You don't have to write any validation code yourself.
PredictionOutput — this defines exactly what the API sends back. Clean and predictable.
This is called a schema — a contract between your API and whoever is calling it.

### What we built
- FastAPI application inside app/main.py
- Two endpoints: GET / and POST /predict
- Input and output schemas using Pydantic

---

### app/main.py - Complete Code Breakdown

#### Imports
- fastapi → the web framework
- HTTPException → returns error responses (e.g. model not loaded)
- BaseModel → from pydantic, used to define input/output structure
- joblib → loads our saved model.pkl from disk
- pandas → builds the input dataframe for model.predict()

---

#### Input Schema (PassengerInput)
- Defines exactly what data the API expects to receive
- Pclass: int → ticket class 1, 2 or 3
- Sex: str → "male" or "female"
- Age: float → passenger age
- SibSp: int → number of siblings/spouses aboard
- Parch: int → number of parents/children aboard
- Fare: float → ticket fare
- Embarked: str → port of embarkation "S", "C" or "Q"
- If wrong data is sent (e.g. text instead of number) FastAPI
  automatically rejects it — no extra validation code needed

---

#### Output Schema (PredictionOutput)
- Defines exactly what the API sends back
- prediction: int → 0 or 1
- survived: str → "Yes" or "No"
- probability: float → confidence score of the prediction

---

#### FastAPI App Creation
- app = FastAPI(...) creates the application
- title and description appear in auto-generated docs page
- version="1.0" labels this as version 1 of this API
- this "app" object is what uvicorn runs

---

#### Model Loading
- joblib.load("saved_models/model.pkl") loads trained model from disk
- runs ONCE when server starts — not on every request
- loading once = fast predictions every time
- try/except handles failure gracefully
  - if model.pkl missing → model = None
  - server still starts, just returns 503 on predict

---

#### Endpoint 1: GET /
- health check endpoint
- returns status, whether model is loaded, version
- used to verify server is alive and running

---

#### Endpoint 2: POST /predict
- main prediction endpoint
- @app.post("/predict") tells FastAPI to run this on POST requests
- passenger: PassengerInput → FastAPI auto-converts incoming JSON
- encoding step:
  - Sex: male → 0, female → 1
  - Embarked: S → 0, C → 1, Q → 2
  - MUST match exactly what we did in train.py
- pd.DataFrame([{...}]) builds single row dataframe
  - model.predict() expects dataframe not plain dictionary
- model.predict(input_data)[0] → returns 0 or 1
- model.predict_proba(input_data)[0][int(prediction)]
  - predict_proba returns [[0.23, 0.77]]
  - [0] gets first row
  - [int(prediction)] gets probability of predicted class

---

#### The Big Picture of app/main.py
JSON request comes in
        ↓
FastAPI validates input against PassengerInput schema
        ↓
Convert Sex and Embarked text to numbers
        ↓
Build pandas DataFrame
        ↓
model.predict() runs
        ↓
Return PredictionOutput as JSON response

train.py     →   The Kitchen (prepares the food)
app/main.p   →   The Waiter (serves it to customers)

train.py — runs ONCE
Download data
clean data
train model
save model.pkl ✅ done, never runs again
Its only job is to create the model.pkl file and stop. You run it once, you're done. It has nothing to do with the API.

app/main.py — runs ALL THE TIME
Server starts → loads model.pkl into memory
                        ↓
User sends request → /predict
                        ↓
API uses loaded model → makes prediction
                        ↓
Returns result to user
Its job is to serve predictions to anyone who asks. It never trains anything. It just loads what train.py already built and uses it.

uvicorn   app.main  :  app   --reload
│         │            │     │
│         │            │     └── auto-restart when you save changes
│         │              the FastAPI object named "app" inside that file
│         └────────────────────the file app/main.py
└───────────────────────the server that runs FastAPI

## Phase 5 - ✅ Done

### Running the server
- Command: uvicorn app.main:app --reload
- uvicorn → server that runs FastAPI
- app.main → file app/main.py
- app → FastAPI object inside that file
- --reload → auto restart on file save

### Testing
- GET / → http://127.0.0.1:8000
  - returns status, model_loaded, version
  - 200 OK means server is running correctly

- POST /predict → http://127.0.0.1:8000/docs
  - tested via Swagger UI
  - 3rd class male age 22 → prediction: 0, survived: No
  - 1st class female age 35 → prediction: 1, survived: Yes

### Key insight
- train.py runs once → creates model.pkl
- app/main.py runs all the time → serves predictions
- model.pkl is the bridge between the two

## Phase 6 - ✅ Done

### What is Postman and why do we use it?
Postman is a tool that lets you send HTTP requests to any API
and see the response. Think of it like a browser but for APIs.

A browser can only do GET requests (visiting a URL).
Postman can do GET, POST, PUT, DELETE — all HTTP methods.
This is why developers use Postman to test APIs properly.

In real world:
- Developers use Postman to test their API before releasing it
- Teams share Postman collections so everyone tests the same way
- It looks professional on your resume
- "Tested REST API using Postman" is a real skill employers look for

---

### What is a HTTP Method?
Every request to an API has a method that tells the server
what you want to do:

- GET → fetch/read something (e.g. health check)
- POST → send data and get something back (e.g. predict)
- PUT → update something
- DELETE → delete something

Our API has two methods:
- GET / → just checking if server is alive, no data needed
- POST /predict → sending passenger data, getting prediction back

---

### What is a Request Body?
When you do a POST request you need to send data to the server.
That data goes in the "body" of the request.

We used:
- Body → raw → JSON
This tells Postman: "I am sending JSON data in this request"

The server (FastAPI) reads this JSON from the body,
validates it against PassengerInput schema and processes it.

---

### What is JSON?
JSON = JavaScript Object Notation
It is the standard format for sending data between
a client (Postman/browser/app) and a server (FastAPI).

Example:
{
  "Pclass": 3,
  "Sex": "male",
  "Age": 22
}

Key rules of JSON:
- Keys must be in double quotes
- String values must be in double quotes
- Numbers do not need quotes
- No trailing commas

---

### What is a Response?
After you click Send, the server processes your request
and sends back a response. The response has:

- Status code → number that tells you if it worked
  - 200 → success
  - 422 → validation error (wrong input)
  - 503 → service unavailable (model not loaded)
  - 404 → not found (wrong URL)

- Body → the actual data returned
  {
    "prediction": 0,
    "survived": "No",
    "probability": 0.91
  }

---

### Tests we performed and why

#### Test 1 - Health Check
Request: GET http://127.0.0.1:8000
Response: status running, model_loaded true
Why: Always test health check first before testing
     other endpoints. Confirms server is alive and
     model loaded correctly.

#### Test 2 - Non Survivor (3rd class male)
Request: POST /predict
Input:
  Pclass: 3 (lowest class, poor passengers)
  Sex: male (men had lower survival priority)
  Age: 22
  Fare: 7.25 (cheap ticket)
  Embarked: S

Response: prediction 0, survived No, probability 0.91
Why this makes sense:
  - 3rd class passengers had least access to lifeboats
  - Men were told "women and children first"
  - Model is 91% confident this person did not survive
  - This matches real Titanic historical data

#### Test 3 - Survivor (1st class female)
Request: POST /predict
Input:
  Pclass: 1 (highest class, wealthy passengers)
  Sex: female (women had higher survival priority)
  Age: 35
  Fare: 53.10 (expensive ticket)
  Embarked: S

Response: prediction 1, survived Yes, probability 1.0
Why this makes sense:
  - 1st class passengers were closest to lifeboats
  - Women and children were prioritized
  - Model is 100% confident this person survived
  - This matches real Titanic historical data

#### Test 4 - Bad Input (wrong data type)
Request: POST /predict
Input: Pclass: "three" (text instead of number)

Response: 422 Unprocessable Entity, invalid integer
Why this is important:
  - We sent wrong data type on purpose
  - FastAPI + Pydantic caught it automatically
  - Returned a clear error message
  - We did not write any validation code ourselves
  - This is called "input validation"
  - In real world bad input can crash your model
    or give wrong predictions — validation prevents this

---

### Swagger UI vs Postman - when to use which

Swagger UI (http://127.0.0.1:8000/docs):
  - Auto generated by FastAPI for free
  - Good for quick testing during development
  - Good for sharing API documentation with others
  - Cannot save requests for later
  - Cannot test complex scenarios easily

Postman:
  - Professional API testing tool
  - Save requests and reuse them anytime
  - Test edge cases and wrong inputs
  - Share test collections with your team
  - Used in real world companies daily

---

### What is Pydantic and why is it powerful?
Pydantic is the library behind our PassengerInput schema.

When a request comes in FastAPI passes the JSON body
through Pydantic which:
  1. Checks all required fields are present
  2. Checks each field is the correct data type
  3. Converts types if possible (e.g. "22" → 22)
  4. Returns a detailed error if anything is wrong

Without Pydantic you would have to write all this
validation code manually. Pydantic does it automatically
just from the class definition.

This is why we defined:
  Pclass: int   → must be a whole number
  Sex: str      → must be text
  Age: float    → must be a decimal number

---

### The complete flow of a /predict request

1. You send POST /predict from Postman with JSON body
2. FastAPI receives the request
3. Pydantic validates the JSON against PassengerInput
   - If invalid → returns 422 error immediately
   - If valid → continues
4. FastAPI calls our predict() function
5. We convert Sex and Embarked text to numbers
6. We build a pandas DataFrame with the input
7. model.predict() runs and returns 0 or 1
8. model.predict_proba() returns confidence score
9. We build PredictionOutput object
10. FastAPI converts it to JSON
11. Response sent back to Postman
12. You see the result in Postman response body