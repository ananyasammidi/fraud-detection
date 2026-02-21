import os

class Settings:
    PROJECT_NAME: str = "AI Fraud Detection Platform"
    PROJECT_VERSION: str = "1.0.0"

    # API settings
    API_PREFIX: str = "/api/v1"
    DEBUG: bool = os.getenv("DEBUG", "False").lower() == "true"

    # ML Model settings
    MODEL_PATH: str = os.getenv("MODEL_PATH", "./models/fraud_model.pkl")
    DATA_PATH: str = os.getenv("DATA_PATH", "./data/processed/transactions.csv")
    TRAIN_DATA_PATH: str = os.getenv("TRAIN_DATA_PATH", "./data/raw/train.csv")
    TEST_DATA_PATH: str = os.getenv("TEST_DATA_PATH", "./data/raw/test.csv")

    # Database settings (placeholder)
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./sql_app.db")

settings = Settings()
