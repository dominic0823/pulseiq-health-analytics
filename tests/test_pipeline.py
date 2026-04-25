import pytest
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.generate_data import generate_health_data

class TestDataGeneration:
    def test_shape(self):
        df = generate_health_data(100)
        assert len(df) == 100

    def test_columns(self):
        df = generate_health_data(100)
        required = ["patient_id","age","bmi","risk_score","risk_category"]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_age_range(self):
        df = generate_health_data(500)
        assert df["age"].min() >= 18
        assert df["age"].max() <= 90

    def test_risk_categories(self):
        df = generate_health_data(500)
        cats = set(df["risk_category"].astype(str).unique())
        assert cats == {"Low", "Medium", "High"}

    def test_no_nulls(self):
        df = generate_health_data(200)
        assert df.isnull().sum().sum() == 0

    def test_risk_score_range(self):
        df = generate_health_data(500)
        assert df["risk_score"].min() >= 0
        assert df["risk_score"].max() <= 100

class TestModels:
    def setup_method(self):
        self.clf = joblib.load("models/risk_classifier.pkl")
        self.reg = joblib.load("models/risk_regressor.pkl")
        with open("models/model_metadata.json") as f:
            self.meta = json.load(f)
        self.features = self.meta["features"]

    def _sample_input(self):
        return np.array([[45, 26.0, 120, 80, 75, 95.0, 200.0, 0, 3.0, 7.0, 5, 0]])

    def test_classifier_predicts(self):
        X = self._sample_input()
        pred = self.clf.predict(X)
        assert pred[0] in [0, 1, 2]

    def test_classifier_proba(self):
        X = self._sample_input()
        proba = self.clf.predict_proba(X)
        assert proba.shape == (1, 3)
        assert abs(proba.sum() - 1.0) < 1e-5

    def test_regressor_predicts(self):
        X = self._sample_input()
        score = self.reg.predict(X)[0]
        assert 0 <= score <= 100

    def test_accuracy_above_threshold(self):
        assert self.meta["classifier_metrics"]["accuracy"] >= 0.85

    def test_r2_above_threshold(self):
        assert self.meta["regressor_metrics"]["r2"] >= 0.95

    def test_feature_count(self):
        assert len(self.features) == 12

if __name__ == "__main__":
    pytest.main([__file__, "-v"])