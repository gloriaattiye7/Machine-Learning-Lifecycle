from pathlib import Path
import numpy as np
import pandas as pd
from fastapi import FastAPI
import joblib
from pydantic import BaseModel

"""
1. To use this API run 
- python -m uvicorn app:app --reload
2. Navigate to "http://127.0.0.1:8000"
3. Enter valid JSON Request Body and press "Execute"
4. Below you see the prediction
(Below the API code are couple valid JSON request bodies to try out)
"""

# Config
ARTIFACTS_DIR = Path("data/artifacts")
MODEL_PATH = ARTIFACTS_DIR / "final_best_model.joblib"

# Load the model
model = joblib.load(MODEL_PATH)

# Initialize FastAPI
app = FastAPI(
    title="Wine Quality Prediction API",
    description="Predict wine quality based on physicochemical "
                "properties using a trained Random Forest model.",
    version="1.0"
)

# Request
class WineFeatures(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float
    # "red" or "white"
    type: str


# Endpoints
@app.get("/")
def root():
    return {"message": "Welcome to the Wine Quality Prediction API!"}

@app.post("/predict")
def predict(data: WineFeatures):
    # Convert input to DataFrame
    df = pd.DataFrame([data.dict()])

    # Rename to match training column names
    df.rename(columns={
        "fixed_acidity": "fixed acidity",
        "volatile_acidity": "volatile acidity",
        "citric_acid": "citric acid",
        "residual_sugar": "residual sugar",
        "free_sulfur_dioxide": "free sulfur dioxide",
        "total_sulfur_dioxide": "total sulfur dioxide"
    }, inplace=True)

    # Feature Engineering
    df["sulfur_ratio"] = df["free sulfur dioxide"] / df["total sulfur dioxide"]
    df["acidity_diff"] = df["fixed acidity"] - df["volatile acidity"]
    df["total_acidity"] = df["fixed acidity"] + df["volatile acidity"]
    df["sugar_alcohol_ratio"] = df["residual sugar"] / df["alcohol"]
    df["density_alcohol_product"] = df["density"] * df["alcohol"]
    df["is_red"] = (df["type"].str.lower() == "red").astype(int)
    df["log_residual_sugar"] = np.log1p(df["residual sugar"])
    df["log_chlorides"] = np.log1p(df["chlorides"])


    # Predict quality
    prediction = model.predict(df)
    predicted_quality = float(prediction[0])

    return {
        "predicted_quality": round(predicted_quality, 2),
        "interpretation": (
            "High quality wine 🍷" if predicted_quality >= 6.8 else
            "Average quality wine 🍇" if predicted_quality >= 5.4 else
            "Low quality wine 🍷"
        )
    }

"""
Low Quality Red
{
  "fixed_acidity": 6.0,
  "volatile_acidity": 0.90,
  "citric_acid": 0.05,
  "residual_sugar": 2.0,
  "chlorides": 0.090,
  "free_sulfur_dioxide": 6.0,
  "total_sulfur_dioxide": 22.0,
  "density": 0.9980,
  "pH": 3.55,
  "sulphates": 0.45,
  "alcohol": 8.8,
  "type": "red"
}

Low Quality White
{
  "fixed_acidity": 5.8,
  "volatile_acidity": 0.60,
  "citric_acid": 0.10,
  "residual_sugar": 6.0,
  "chlorides": 0.075,
  "free_sulfur_dioxide": 15.0,
  "total_sulfur_dioxide": 60.0,
  "density": 0.9968,
  "pH": 3.65,
  "sulphates": 0.35,
  "alcohol": 9.0,
  "type": "white"
}

---

Average Quality Red
{
  "fixed_acidity": 7.2,
  "volatile_acidity": 0.45,
  "citric_acid": 0.25,
  "residual_sugar": 2.3,
  "chlorides": 0.070,
  "free_sulfur_dioxide": 14.0,
  "total_sulfur_dioxide": 48.0,
  "density": 0.9962,
  "pH": 3.40,
  "sulphates": 0.70,
  "alcohol": 10.8,
  "type": "red"
}

Average Quality White
{
  "fixed_acidity": 6.5,
  "volatile_acidity": 0.30,
  "citric_acid": 0.35,
  "residual_sugar": 3.0,
  "chlorides": 0.045,
  "free_sulfur_dioxide": 30.0,
  "total_sulfur_dioxide": 100.0,
  "density": 0.9925,
  "pH": 3.25,
  "sulphates": 0.60,
  "alcohol": 11.5,
  "type": "white"
}

---

ALMOST High quality Red
{ 
 "fixed_acidity": 7.2,
 "volatile_acidity": 0.13,  
 "citric_acid": 0.70, 
 "residual_sugar": 1.8,
 "chlorides": 0.020,  
 "free_sulfur_dioxide": 24.1,
 "total_sulfur_dioxide": 69.1, 
 "density": 0.9911, "pH": 3.35, 
 "sulphates": 1.25, 
 "alcohol": 16.3, 
 "type": "red" 
}

High quality White
{
  "fixed_acidity": 6.1,
  "volatile_acidity": 0.10,
  "citric_acid": 0.58,
  "residual_sugar": 0.9,
  "chlorides": 0.020,
  "free_sulfur_dioxide": 52.0,
  "total_sulfur_dioxide": 120.0,
  "density": 0.9880,
  "pH": 3.24,
  "sulphates": 1.20,
  "alcohol": 14.8,
  "type": "white"
}
"""
