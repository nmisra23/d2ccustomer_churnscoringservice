import os
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Literal

app = FastAPI(
    title="Customer Churn Scoring Service",
    description="FastAPI service utilizing a pre-trained serialized model pipeline artifact for CRM systems.",
    version="1.0.0"
)

# Global variable to hold the loaded pipeline dictionary artifact
pipeline_artifact = None


@app.on_event("startup")
def load_serialized_artifact():
    global pipeline_artifact
    # Path configuration checking both immediate and parent directories
    possible_paths = [
        os.path.join(os.path.dirname(__file__), '..', 'model.pkl'),
        'model.pkl',
        '/app/model.pkl'
    ]

    artifact_path = None
    for path in possible_paths:
        if os.path.exists(path):
            artifact_path = path
            break

    if not artifact_path:
        raise RuntimeError(
            "CRITICAL ERROR: 'model.pkl' file was not found in the deployment directory. "
            "Please ensure your pre-existing 'model.pkl' is uploaded to the root directory."
        )

    try:
        pipeline_artifact = joblib.load(artifact_path)
        print(f"Successfully loaded model pipeline from: {artifact_path}")
    except Exception as e:
        raise RuntimeError(f"Failed to deserialize 'model.pkl': {str(e)}")


class CustomerInput(BaseModel):
    tenure_months: int = Field(..., description="Months with company", ge=0)
    monthly_charges: float = Field(..., description="Monthly service charges amount", ge=0.0)
    total_charges: float = Field(..., description="Accumulated lifetime charges amount", ge=0.0)
    support_tickets_30d: int = Field(..., description="Support interactions over the last 30 days", ge=0)
    usage_drop_percentage: float = Field(..., description="Usage drop ratio (e.g. 0.35 represents 35% decline)")
    paperless_billing: int = Field(..., description="1 for enabled, 0 otherwise", ge=0, le=1)
    contract_type: Literal['Month-to-Month', 'One-Year', 'Two-Year'] = Field(...,
                                                                             description="Billing contract strategy")

    class Config:
        json_schema_extra = {
            "example": {
                "tenure_months": 12,
                "monthly_charges": 75.5,
                "total_charges": 906.0,
                "support_tickets_30d": 4,
                "usage_drop_percentage": 0.35,
                "paperless_billing": 1,
                "contract_type": "Month-to-Month"
            }
        }


class PredictResponse(BaseModel):
    churn_probability: float
    predicted_class: int
    risk_level: str
    risk_explanation: str


def generate_explanation(customer: CustomerInput, prob: float) -> str:
    """Dynamic generator to return actionable risk drivers for the retention CRM."""
    if prob < 0.35:
        return "Customer exhibits healthy behavioral patterns and a low overall risk profile."

    factors = []
    if customer.support_tickets_30d > 3:
        factors.append(f"high recent support ticket count ({customer.support_tickets_30d} tickets)")
    if customer.contract_type == 'Month-to-Month':
        factors.append("a short-term Month-to-Month contract")
    if customer.usage_drop_percentage > 0.3:
        factors.append(f"a significant usage drop of {customer.usage_drop_percentage * 100:.1f}%")
    if customer.tenure_months < 6:
        factors.append(f"low enterprise tenure ({customer.tenure_months} months)")

    if factors:
        return "Elevated churn risk is primarily driven by: " + ", ".join(factors) + "."
    return "The churn risk is distributed across baseline usage metrics without a single dominant driver."


def compute_inference(customer: CustomerInput) -> PredictResponse:
    if pipeline_artifact is None:
        raise HTTPException(status_code=503, detail="Prediction model artifact is currently uninitialized.")

    # Extract components from the pre-trained dictionary structure
    scaler = pipeline_artifact['scaler']
    xgb_model = pipeline_artifact['model']
    # Fallback to business-aware 0.35 if threshold key is missing from original dictionary
    threshold = pipeline_artifact.get('threshold', 0.35)

    # Re-map Categorical Contract strings exactly matching One-Hot Encoder layout from training
    contract_one_year = 1 if customer.contract_type == 'One-Year' else 0
    contract_two_year = 1 if customer.contract_type == 'Two-Year' else 0

    # Construct exact ordered layout required by the pre-fit scaler
    feature_vector = [
        customer.tenure_months,
        customer.monthly_charges,
        customer.total_charges,
        customer.support_tickets_30d,
        customer.usage_drop_percentage,
        customer.paperless_billing,
        contract_one_year,
        contract_two_year
    ]

    # Scale input values using the fit scaler parameters
    scaled_features = scaler.transform(np.array([feature_vector]))

    # Calculate inference values
    prob = float(xgb_model.predict_proba(scaled_features)[:, 1][0])
    pred_class = 1 if prob >= threshold else 0

    if prob >= 0.70:
        risk_level = "high"
    elif prob >= 0.35:
        risk_level = "medium"
    else:
        risk_level = "low"

    explanation = generate_explanation(customer, prob)

    return PredictResponse(
        churn_probability=round(prob, 4),
        predicted_class=pred_class,
        risk_level=risk_level,
        risk_explanation=explanation
    )


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict_single(customer: CustomerInput):
    try:
        return compute_inference(customer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch_predict", response_model=List[PredictResponse])
def predict_batch(customers: List[CustomerInput]):
    try:
        return [compute_inference(c) for c in customers]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))