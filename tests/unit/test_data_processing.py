import pandas as pd
import numpy as np
from src.data_processing.pipeline import DataPipeline

def test_load_data():
    pipeline = DataPipeline()
    dummy_data = "col1,col2,target\n1,2,0\n3,4,1"
    with open("temp_data.csv", "w") as f:
        f.write(dummy_data)
    df = pipeline.load_data("temp_data.csv")
    assert not df.empty
    assert list(df.columns) == ["col1", "col2", "target"]
    import os
    os.remove("temp_data.csv")

def test_preprocess():
    pipeline = DataPipeline()
    df = pd.DataFrame({
        'feature_a': [10, 20, 30],
        'feature_b': [1, 2, 3],
        'is_fraud': [0, 1, 0]
    })
    processed_df = pipeline.preprocess(df.drop(columns=['is_fraud']))
    assert processed_df.shape == (3, 2)
    assert np.isclose(processed_df.mean().sum(), 0.0)
    assert np.isclose(processed_df.std().sum(), 2.0)

)

