from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": False}

def test_predict_fraud_no_model():
    response = client.post("/api/v1/predict", json={"features": [1.0, 2.0, 3.0, 4.0, 5.0]})
    assert response.status_code == 500
    assert "Model not loaded" in response.json()["detail"]
