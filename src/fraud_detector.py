import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, classification_report

class FraudDetector:
    def __init__(self, contamination=0.01):
        self.model = IsolationForest(contamination=contamination, random_state=42)

    def train(self, X):
        self.model.fit(X)

    def predict(self, X):
        predictions = self.model.predict(X)
        return np.where(predictions == -1, 1, 0)  # 1 for fraud, 0 for legitimate

    def evaluate(self, X, y_true):
        y_pred = self.predict(X)
        accuracy = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred)
        return accuracy, report

if __name__ == "__main__":
    np.random.seed(42)
    num_samples = 1000
    num_features = 5

    X_legit = np.random.randn(int(num_samples * 0.99), num_features) * 2 + 5
    y_legit = np.zeros(int(num_samples * 0.99))

    X_fraud = np.random.randn(int(num_samples * 0.01), num_features) * 10 + 20
    y_fraud = np.ones(int(num_samples * 0.01))

    X = np.vstack((X_legit, X_fraud))
    y = np.hstack((y_legit, y_fraud))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    detector = FraudDetector(contamination=0.01)
    detector.train(X_train)

    accuracy, report = detector.evaluate(X_test, y_test)

    print(f"Model Accuracy: {accuracy:.2f}")
    print("Classification Report:")
    print(report)

    sample_transaction_legit = np.array([[5.1, 4.9, 5.2, 5.0, 4.8]])
    sample_transaction_fraud = np.array([[21.0, 19.5, 22.1, 20.5, 18.9]])

    print(f"Prediction for legitimate transaction: {detector.predict(sample_transaction_legit)[0]}")
    print(f"Prediction for fraudulent transaction: {detector.predict(sample_transaction_fraud)[0]}")
