import os
import pandas as pd
import numpy as np
from src.data_processing.pipeline import DataPipeline
from src.models.trainer import ModelTrainer
from src.models.predictor import FraudPredictor
from config.settings import settings

def test_full_fraud_detection_pipeline():
    # Setup paths
    test_data_path = "./data/raw/integration_test_data.csv"
    test_model_path = "./models/integration_test_model.pkl"

    # Create dummy data for integration test
    os.makedirs(os.path.dirname(test_data_path), exist_ok=True)
    num_samples = 200
    num_features = 5
    X_legit = np.random.randn(int(num_samples * 0.9), num_features) * 2 + 5
    y_legit = np.zeros(int(num_samples * 0.9))
    X_fraud = np.random.randn(int(num_samples * 0.1), num_features) * 10 + 20
    y_fraud = np.ones(int(num_samples * 0.1))
    X_combined = np.vstack((X_legit, X_fraud))
    y_combined = np.hstack((y_legit, y_fraud))
    dummy_df = pd.DataFrame(X_combined, columns=[f'feature_{i}' for i in range(num_features)])
    dummy_df["is_fraud"] = y_combined
    dummy_df.to_csv(test_data_path, index=False)

    # 1. Train the model
    trainer = ModelTrainer(data_path=test_data_path, model_path=test_model_path)
    trainer.train_model()
    assert os.path.exists(test_model_path)

    # 2. Make predictions using the predictor
    predictor = FraudPredictor(model_path=test_model_path)
    sample_data = np.array([[5.1, 4.9, 5.2, 5.0, 4.8]]) # Legitimate-like
    fraud_prediction = predictor.predict(sample_data)
    assert fraud_prediction[0] in [0, 1]

    sample_data_fraud = np.array([[21.0, 19.5, 22.1, 20.5, 18.9]]) # Fraud-like
    fraud_prediction_fraud = predictor.predict(sample_data_fraud)
    assert fraud_prediction_fraud[0] in [0, 1]

    # Clean up
    os.remove(test_data_path)
    os.remove(test_model_path)
    os.rmdir(os.path.dirname(test_data_path))
    os.rmdir(os.path.dirname(test_model_path))
