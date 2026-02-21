import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from src.models.trainer import ModelTrainer
from src.models.predictor import FraudPredictor
from config.settings import settings
import os
import joblib

def test_model_trainer():
    # Create dummy data for testing
    dummy_train_path = "./data/raw/test_train.csv"
    os.makedirs(os.path.dirname(dummy_train_path), exist_ok=True)
    dummy_df = pd.DataFrame({
        'feature_0': np.random.rand(100),
        'feature_1': np.random.rand(100),
        'is_fraud': np.random.randint(0, 2, 100)
    })
    dummy_df.to_csv(dummy_train_path, index=False)

    trainer = ModelTrainer(data_path=dummy_train_path, model_path="./models/test_fraud_model.pkl")
    trainer.train_model()

    assert os.path.exists("./models/test_fraud_model.pkl")
    loaded_model = joblib.load("./models/test_fraud_model.pkl")
    assert isinstance(loaded_model, IsolationForest)

    os.remove(dummy_train_path)
    os.remove("./models/test_fraud_model.pkl")

def test_fraud_predictor():
    # Create a dummy model for testing
    dummy_model_path = "./models/dummy_fraud_model.pkl"
    os.makedirs(os.path.dirname(dummy_model_path), exist_ok=True)
    dummy_model = IsolationForest(random_state=42)
    dummy_model.fit(np.array([[1,2,3,4,5], [6,7,8,9,10]]))
    joblib.dump(dummy_model, dummy_model_path)

    predictor = FraudPredictor(model_path=dummy_model_path)
    sample_data = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    prediction = predictor.predict(sample_data)
    assert prediction.shape == (1,)
    assert prediction[0] in [0, 1]

    os.remove(dummy_model_path)
