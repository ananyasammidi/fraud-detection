import joblib
import numpy as np
import os

class FraudPredictor:
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = self._load_model()

    def _load_model(self):
        if not os.path.exists(self.model_path):
            print(f"Model file not found at {self.model_path}. Please train the model first.")
            return None
        return joblib.load(self.model_path)

    def predict(self, data):
        if self.model is None:
            raise ValueError("Model not loaded. Cannot make predictions.")
        predictions = self.model.predict(data)
        return np.where(predictions == -1, 1, 0) # 1 for fraud, 0 for legitimate
