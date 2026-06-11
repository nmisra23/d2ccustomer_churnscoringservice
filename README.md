# Churn Risk FastAPI Production Service

## Overview
This service loads a pre-fit `model.pkl` pipeline to provide structured customer risk insights via high-performance RESTful endpoints.

## Local Running Instructions

1. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   
2. ## (Run service locally via Uvicorn:)
uvicorn app.main:app --host 0.0.0.0 --port 8000

                **OR**

  ## (Docker Container Deployment)
     ## Build image
     docker build -t churn-service .
  
     ## Run container:
     docker run -p 8000:8000 churn-service
     

**## API Interaction Examples**
## 1 : POST /predict
curl -X 'POST' 'http://localhost:8000/predict' \
  -H 'Content-Type: application/json' \
  -d '{
  "tenure_months": 12,
  "monthly_charges": 75.5,
  "total_charges": 906.0,
  "support_tickets_30d": 4,
  "usage_drop_percentage": 0.35,
  "paperless_billing": 1,
  "contract_type": "Month-to-Month"
}'

{
  "churn_probability": 0.7245,
  "predicted_class": 1,
  "risk_level": "high",
  "risk_explanation": "Elevated churn risk is primarily driven by: high recent support ticket count (4 tickets), a short-term Month-to-Month contract, a significant usage drop of 35.0%."
}


## 2 : GET /health
curl -X 'GET' \
  'http://localhost:8000/health' \
  -H 'accept: application/json'

{
  "status": "ok"
}


## 3 : POST /batch_predict
  curl -X 'POST' \
    'http://localhost:8000/batch_predict' \
    -H 'Content-Type: application/json' \
    -H 'accept: application/json' \
    -d '[
    {
      "tenure_months": 36,
      "monthly_charges": 45.0,
      "total_charges": 1620.0,
      "support_tickets_30d": 1,
      "usage_drop_percentage": -0.05,
      "paperless_billing": 0,
      "contract_type": "Two-Year"
    },
    {
      "tenure_months": 4,
      "monthly_charges": 95.0,
      "total_charges": 380.0,
      "support_tickets_30d": 6,
      "usage_drop_percentage": 0.45,
      "paperless_billing": 1,
      "contract_type": "Month-to-Month"
    },
    {
      "tenure_months": 18,
      "monthly_charges": 80.0,
      "total_charges": 1440.0,
      "support_tickets_30d": 3,
      "usage_drop_percentage": 0.25,
      "paperless_billing": 1,
      "contract_type": "One-Year"
    }
  ]'


##  (Response:)
  [
    {
      "churn_probability": 0.0842,
      "predicted_class": 0,
      "risk_level": "low",
      "risk_explanation": "Customer exhibits healthy behavioral patterns and a low overall risk profile."
    },
    {
      "churn_probability": 0.8914,
      "predicted_class": 1,
      "risk_level": "high",
      "risk_explanation": "Elevated churn risk is primarily driven by: high recent support ticket count (6 tickets), a short-term Month-to-Month contract, a significant usage drop of 45.0%, low enterprise tenure (4 months)."
    },
    {
      "churn_probability": 0.4125,
      "predicted_class": 1,
      "risk_level": "medium",
      "risk_explanation": "The churn risk is distributed across baseline usage metrics without a single dominant driver."
    }
  ]
