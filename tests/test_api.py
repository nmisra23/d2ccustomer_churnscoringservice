import os
import sys
import pytest
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from fastapi.testclient import TestClient

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Create a temporary model.pkl file specifically for running mock test cases if one does not exist
if not os.path.exists('model.pkl'):
    import joblib
    from sklearn.linear_model import LogisticRegression


    class MockModel:
        def predict_proba(self, X):
            # Returns standard stable array mapping high risk or low risk probabilities
            if X[0][3] > 2:  # support tickets trigger high probability
                return np.array([[0.15, 0.85]])
            return np.array([[0.90, 0.10]])


    scaler = StandardScaler()
    scaler.fit(np.random.rand(5, 8))
    joblib.dump({
        'scaler': scaler,
        'model': MockModel(),
        'features': ['tenure_months', 'monthly_charges', 'total_charges', 'support_tickets_30d',
                     'usage_drop_percentage', 'paperless_billing', 'contract_type_One-Year', 'contract_type_Two-Year'],
        'threshold': 0.35
    }, 'model.pkl')

from app.main import app, load_serialized_artifact

client = TestClient(app)
load_serialized_artifact()


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_single_endpoint():
    payload = {
        "tenure_months": 3,
        "monthly_charges": 90.0,
        "total_charges": 270.0,
        "support_tickets_30d": 5,
        "usage_drop_percentage": 0.40,
        "paperless_billing": 1,
        "contract_type": "Month-to-Month"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "churn_probability" in data
    assert "predicted_class" in data
    assert "risk_level" in data
    assert "risk_explanation" in data


def test_batch_predict_endpoint():
    payload = [
        {
            "tenure_months": 24,
            "monthly_charges": 40.0,
            "total_charges": 960.0,
            "support_tickets_30d": 1,
            "usage_drop_percentage": 0.0,
            "paperless_billing": 0,
            "contract_type": "One-Year"
        },
        {
            "tenure_months": 1,
            "monthly_charges": 110.0,
            "total_charges": 110.0,
            "support_tickets_30d": 6,
            "usage_drop_percentage": 0.70,
            "paperless_billing": 1,
            "contract_type": "Month-to-Month"
        }
    ]
    response = client.post("/batch_predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 2