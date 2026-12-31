
from fastapi import FastAPI
from pathlib import Path
import pandas as pd 
import joblib
from app.schemas import CustomerData

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR/"models"

model = joblib.load(MODEL_DIR/"churn_model.pkl")
scaler = joblib.load(MODEL_DIR/"scaler.pkl")
features = joblib.load(MODEL_DIR/"features.pkl")
categories = joblib.load(MODEL_DIR/"categories.pkl")

numerical_columns = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API"}

@app.post("/predict")
def predict_churn(customer:CustomerData):

    data = pd.DataFrame([customer.model_dump()])
    for col , values in categories.items():
        data[col] = pd.Categorical(
            data[col],categories=values
        )

    data[numerical_columns] = scaler.transform(
        data[numerical_columns]
    )

    data = pd.get_dummies(
        data,
        drop_first=True,
        dtype=int
    )
    data = data.reindex(columns=features, fill_value=0)
    
    prediction = model.predict(data)[0]

    probability = model.predict_proba(data)[0][1]
    return {
        "prediction": "Yes" if prediction == 1 else "No",
        "churn_probability": round(float(probability), 4)
    }