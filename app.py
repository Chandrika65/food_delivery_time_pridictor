import pandas as pd
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

# Load model
model = joblib.load("delivery_time_model.pkl")

# FastAPI app
app = FastAPI()

# Input Schema
class DeliveryInput(BaseModel):
    distance_km: float
    prep_time_min: float
    rider_count_nearby: float
    traffic_level: int
    weather_condition: int
    rain_intensity: float
    order_hour: float
    day_of_week: float
    is_weekend: int
    is_festival: int
    restaurant_rating: float
    restaurant_load: float
    avg_speed_zone: float
    route_type: int
    order_type: int
    payment_type: int
    food_type: int
    stacked_order: int
    cancellation_risk: float
    previous_delay_avg: float
    city_zone: int
    pickup_delay_buffer: float


@app.get("/")
def home():
    return {"message": "Food Delivery Time Predictor API"}


@app.post("/predict")
def predict(data: DeliveryInput):

    # Convert input to DataFrame
    df = pd.DataFrame([data.dict()])

    # Prediction
    prediction = model.predict(df)

    return {
        "Predicted Delivery Time": round(prediction[0], 2)
    }