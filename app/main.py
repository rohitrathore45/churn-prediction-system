from fastapi import FastAPI
from pydantic import BaseModel
from app.model import predict_churn

app = FastAPI()

# Input Schema
class CustomerData(BaseModel):
    tenure: float
    MonthlyCharges: float
    TotalCharges: float
    Contract: str
    TechSupport: str
    OnlineSecurity: str
    InternetService: str
    PaymentMethod: str

@app.get("/")
def home():
    return {"message": "Churn Prediction API Running 🚀"}

@app.post("/predict")
def predict(data: CustomerData):
    input_data = data.dict()
    prob, reasons = predict_churn(input_data)

    risk = "High" if prob > 0.7 else "Medium" if prob > 0.4 else "Low"

    return {
        "churn_probability": round(prob, 2),
        "risk": risk,
        "top_reasons": reasons
    }