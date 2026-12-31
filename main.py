
from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# File paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(
    os.getenv("MODEL_PATH", BASE_DIR / "model.joblib")
)

bundle = None


# Load trained model
@asynccontextmanager
async def lifespan(app: FastAPI):
    global bundle

    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}. "
            "Run python train.py first."
        )

    loaded = joblib.load(MODEL_PATH)

    if (
        not isinstance(loaded, dict)
        or "pipeline" not in loaded
        or "features" not in loaded
    ):
        raise RuntimeError("Invalid model bundle.")

    bundle = loaded

    print("\nML model loaded successfully!")
    print("Model path:", MODEL_PATH)
    print("Model classes:", bundle["pipeline"].classes_)

    yield

    bundle = None


app = FastAPI(
    title="UPI Fraud Detection API",
    version="1.0.0",
    lifespan=lifespan,
)


# CORS configuration
raw_origins = os.getenv(
    "FRONTEND_ORIGIN",
    "http://localhost:8080"
)

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in raw_origins.split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Input validation
class TransactionRequest(BaseModel):
    amount: float = Field(..., gt=0)
    location: Literal[
        "Bangalore",
        "Chennai",
        "Delhi",
        "Foreign",
        "Hyderabad",
        "Kolkata",
        "Mumbai",
        "Unknown",
    ]

    merchant_category: Literal[
        "Bills",
        "Food",
        "Shopping",
        "Transfer",
        "Travel",
    ]

    hour: int = Field(..., ge=0, le=23)
    sender_id: int = Field(..., ge=0)
    receiver_id: int = Field(..., ge=0)


# Output structure
class PredictionResponse(BaseModel):
    is_fraud: int
    label: str
    fraud_probability: float


# Health endpoint
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": bundle is not None,
        "model_path": str(MODEL_PATH),
    }


# Prediction endpoint
@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(payload: TransactionRequest):

    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded.",
        )

    pipeline = bundle["pipeline"]
    features = bundle["features"]

    # Prepare transaction data
    data = payload.model_dump()
    row = pd.DataFrame([data])[features]

    try:
        # Calculate probabilities
        probabilities = pipeline.predict_proba(row)[0]

        # Identify fraud class
        classes = list(pipeline.classes_)
        fraud_class = bundle.get("fraud_class", 1)

        if fraud_class not in classes:
            raise ValueError("Fraud class 1 not found.")

        fraud_index = classes.index(fraud_class)

        # Extract fraud probability
        fraud_probability = float(
            probabilities[fraud_index]
        )

        # Debug information
        print("\n========== MODEL DEBUG ==========")
        print("Transaction:", data)
        print("Model classes:", classes)
        print("All probabilities:", probabilities)
        print("Fraud probability:", fraud_probability)
        print("=================================\n")

        # Prediction
        prediction = int(fraud_probability >= 0.5)

        label = (
            "FRAUD"
            if prediction == 1
            else "LEGITIMATE"
        )

        return PredictionResponse(
            is_fraud=prediction,
            label=label,
            fraud_probability=round(
                fraud_probability, 8
            ),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        ) from error
