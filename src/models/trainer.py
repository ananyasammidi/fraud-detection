import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, classification_report
from joblib import dump
import os

from config.settings import settings
from src.data_processing.pipeline import DataPipeline

class ModelTrainer:
    def __init__(self, model_path=settings.MODEL_PATH, data_path=settings.TRAIN_DATA_PATH):
        self.model_path = model_path
        self.data_path = data_path
        self.pipeline = DataPipeline()
        self.model = IsolationForest(contamination=0.01, random_state=42)

    def train_model(self):
        print("Loading and processing data...")
        # Create dummy data if files don't exist for demonstration
        if not os.path.exists(self.data_path):
            print(f"Creating dummy data at {self.data_path}")
            os.makedirs(os.path.dirname(self.data_path), exist_ok=True)
            num_samples = 1000
            num_features = 5
            X_legit = np.random.randn(int(num_samples * 0.99), num_features) * 2 + 5
            y_legit = np.zeros(int(num_samples * 0.99))
            X_fraud = np.random.randn(int(num_samples * 0.01), num_features) * 10 + 20
            y_fraud = np.ones(int(num_samples * 0.01))
            X_combined = np.vstack((X_legit, X_fraud))
            y_combined = np.hstack((y_legit, y_fraud))
            dummy_df = pd.DataFrame(X_combined, columns=[f'feature_{i}' for i in range(num_features)])
            dummy_df['is_fraud'] = y_combined
            dummy_df.to_csv(self.data_path, index=False)

        X_train, X_test, y_train, y_test = self.pipeline.run_pipeline(self.data_path, target_column='is_fraud')

        print("Training model...")
        self.model.fit(X_train)

        print("Evaluating model...")
        y_pred = self.model.predict(X_test)
        y_pred_binary = np.where(y_pred == -1, 1, 0)
        accuracy = accuracy_score(y_test, y_pred_binary)
        report = classification_report(y_test, y_pred_binary)

        print(f"Model Accuracy: {accuracy:.2f}")
        print("Classification Report:")
        print(report)

        print(f"Saving model to {self.model_path}")
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        dump(self.model, self.model_path)
        print("Model training complete.")

if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.train_model()
