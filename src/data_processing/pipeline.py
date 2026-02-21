import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class DataPipeline:
    def __init__(self, random_state=42):
        self.scaler = StandardScaler()
        self.random_state = random_state

    def load_data(self, filepath):
        return pd.read_csv(filepath)

    def preprocess(self, df):
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if 'is_fraud' in numeric_cols:
            numeric_cols.remove('is_fraud')
        df[numeric_cols] = self.scaler.fit_transform(df[numeric_cols])
        return df

    def split_data(self, X, y, test_size=0.2):
        return train_test_split(X, y, test_size=test_size, random_state=self.random_state, stratify=y)

    def run_pipeline(self, filepath, target_column='is_fraud', test_size=0.2):
        df = self.load_data(filepath)
        X = df.drop(columns=[target_column])
        y = df[target_column]
        X_processed = self.preprocess(X)
        X_train, X_test, y_train, y_test = self.split_data(X_processed, y, test_size)
        return X_train, X_test, y_train, y_test
