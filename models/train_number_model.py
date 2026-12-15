"""
train_number_model.py
Trains the Random Forest "number behavior" model and saves it to
artifacts/number_rf_model.joblib.

If you already have a labeled dataset (e.g. exported call-log history
with a spam/not-spam label per number), replace `generate_synthetic_dataset()`
below with code that loads your real CSV/Mongo data into the same
feature columns (see models/number_model.py::FEATURE_NAMES).
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

from config import config
from models.number_model import FEATURE_NAMES


def generate_synthetic_dataset(n_samples=4000, random_state=42):
    """
    Generates a synthetic but realistic dataset for demo/training purposes.
    Spam numbers tend to: have more reports, higher spam-report ratio,
    call very frequently, have short call durations, call repeatedly in
    a day, and call more at night.
    """
    rng = np.random.default_rng(random_state)
    n_spam = n_samples // 2
    n_legit = n_samples - n_spam

    def make_rows(n, spam: bool):
        if spam:
            total_reports = rng.poisson(8, n) + 1
            spam_ratio = np.clip(rng.normal(0.75, 0.15, n), 0, 1)
            call_count = rng.poisson(25, n) + 1
            avg_duration = np.clip(rng.normal(6, 4, n), 0, None)
            short_call_ratio = np.clip(rng.normal(0.6, 0.2, n), 0, 1)
            repeated_calls = rng.poisson(5, n)
            night_ratio = np.clip(rng.normal(0.35, 0.2, n), 0, 1)
            call_freq = np.clip(rng.normal(6, 3, n), 0, None)
        else:
            total_reports = rng.poisson(0.5, n)
            spam_ratio = np.clip(rng.normal(0.05, 0.08, n), 0, 1)
            call_count = rng.poisson(4, n) + 1
            avg_duration = np.clip(rng.normal(90, 60, n), 0, None)
            short_call_ratio = np.clip(rng.normal(0.1, 0.1, n), 0, 1)
            repeated_calls = rng.poisson(0.8, n)
            night_ratio = np.clip(rng.normal(0.05, 0.05, n), 0, 1)
            call_freq = np.clip(rng.normal(0.8, 0.5, n), 0, None)

        return pd.DataFrame({
            "total_reports": total_reports,
            "spam_reports_ratio": spam_ratio,
            "call_count": call_count,
            "avg_duration_seconds": avg_duration,
            "short_call_ratio": short_call_ratio,
            "repeated_calls_per_day_max": repeated_calls,
            "night_call_ratio": night_ratio,
            "call_frequency_per_day": call_freq,
            "label": 1 if spam else 0,
        })

    df = pd.concat([make_rows(n_spam, True), make_rows(n_legit, False)], ignore_index=True)
    return df.sample(frac=1, random_state=random_state).reset_index(drop=True)


def main():
    os.makedirs(config.MODEL_DIR, exist_ok=True)

    print("Generating training data...")
    df = generate_synthetic_dataset()

    X = df[FEATURE_NAMES]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training RandomForestClassifier...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\nEvaluation on held-out test set:")
    print(classification_report(y_test, y_pred, target_names=["not_spam", "spam"]))

    joblib.dump(model, config.NUMBER_MODEL_PATH)
    print(f"\nSaved model to {config.NUMBER_MODEL_PATH}")


if __name__ == "__main__":
    main()