"""
train_sms_model.py
Trains the TF-IDF + Multinomial Naive Bayes SMS spam classifier and
saves both the fitted vectorizer and model to artifacts/.

Recommended real dataset: the public "SMS Spam Collection" dataset
(UCI / Kaggle, ~5,500 labeled messages, columns: label, message).
Download it as data/sms_spam_dataset.csv with columns "label" (ham/spam)
and "message", and this script will pick it up automatically.

If that file isn't present, a small bundled synthetic sample is used
instead so the pipeline still runs end-to-end for development.
"""

import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

from config import config

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "sms_spam_dataset.csv")
FALLBACK_SAMPLE_PATH = os.path.join(os.path.dirname(__file__), "data", "sms_spam_sample.csv")


def load_dataset() -> pd.DataFrame:
    path = DATA_PATH if os.path.exists(DATA_PATH) else FALLBACK_SAMPLE_PATH
    print(f"Loading SMS dataset from {path}")
    df = pd.read_csv(path)
    df = df.rename(columns={c: c.strip().lower() for c in df.columns})
    df["label_num"] = (df["label"].str.strip().str.lower() == "spam").astype(int)
    return df


def main():
    os.makedirs(config.MODEL_DIR, exist_ok=True)

    df = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label_num"], test_size=0.2, random_state=42, stratify=df["label_num"]
    )

    print("Fitting TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training MultinomialNB...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    print("\nEvaluation on held-out test set:")
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    joblib.dump(model, config.SMS_MODEL_PATH)
    joblib.dump(vectorizer, config.SMS_VECTORIZER_PATH)
    print(f"\nSaved model to {config.SMS_MODEL_PATH}")
    print(f"Saved vectorizer to {config.SMS_VECTORIZER_PATH}")


if __name__ == "__main__":
    main()