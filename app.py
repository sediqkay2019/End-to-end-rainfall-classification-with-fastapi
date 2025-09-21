from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# Load trained pipeline
pipeline = joblib.load("rainfall_model.pkl")

# FastAPI app
app = FastAPI(title="Rainfall Prediction API")

# Define input schema (based on your dataset)


class WeatherData(BaseModel):
    day: int
    pressure: float
    maxtemp: float
    temparature: float
    mintemp: float
    dewpoint: float
    humidity: int
    cloud: int
    sunshine: float
    winddirection: float
    windspeed: float


@app.get("/")
def home():
    return {"message": "🌦 Rainfall Prediction API is running!"}


@app.post("/predict")
def predict(data: WeatherData):
    # Convert input to DataFrame
    df = pd.DataFrame([data.dict()])

    # Run prediction
    prediction = pipeline.predict(df)[0]

    # Convert to readable result
    result = "yes" if prediction == 1 else "no"

    return {"rainfall_prediction": result}
