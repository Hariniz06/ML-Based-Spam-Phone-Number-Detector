"""
models/number_model.py
Wraps the existing Random Forest "is this number spam" model.

Feature order matters for both prediction AND SHAP explanations, so it's
defined once here (FEATURE_NAMES) and reused everywhere.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from config import config

# Keep this list in sync with train_number_model.py and call_behavior.py
FEATURE_NAMES = [
    "total_reports",
    "spam_reports_ratio",
    "call_count",
    "avg_duration_seconds",
    "short_call_ratio",
    "repeated_calls_per_day_max",
    "night_call_ratio",
    "call_frequency_per_day",
]


class NumberModel:
    def __init__(self):
        self.model: RandomForestClassifier | None = None
        self._load()

    def _load(self):
        if os.path.exists(config.NUMBER_MODEL_PATH):
            self.model = joblib.load(config.NUMBER_MODEL_PATH)
        else:
            self.model = None  # caller should run train_number_model.py first

    def is_ready(self) -> bool:
        return self.model is not None

    def build_feature_vector(self, profile: dict, call_features: dict) -> np.ndarray:
        total_reports = profile.get("total_reports", 0) if profile else 0
        spam_reports = profile.get("spam_reports", 0) if profile else 0
        spam_ratio = (spam_reports / total_reports) if total_reports else 0.0

        row = [
            total_reports,
            round(spam_ratio, 4),
            call_features["call_count"],
            call_features["avg_duration_seconds"],
            call_features["short_call_ratio"],
            call_features["repeated_calls_per_day_max"],
            call_features["night_call_ratio"],
            call_features["call_frequency_per_day"],
        ]
        return np.array(row, dtype=float).reshape(1, -1)

    def predict_proba(self, feature_vector: np.ndarray) -> float:
        if self.model is None:
            # graceful fallback if the model hasn't been trained yet
            return 0.0
        return float(self.model.predict_proba(feature_vector)[0][1])


number_model = NumberModel()