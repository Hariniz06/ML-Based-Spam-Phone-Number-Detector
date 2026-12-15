"""
models/sms_model.py
NLP-based SMS spam classifier: TF-IDF vectorizer + Multinomial Naive Bayes.

This is the "multi-modal" half of the system -- it looks at message
CONTENT, independent of the calling-number behavior features used by
the Random Forest model.
"""

import os
import joblib

from config import config


class SMSModel:
    def __init__(self):
        self.vectorizer = None
        self.model = None
        self._load()

    def _load(self):
        if os.path.exists(config.SMS_MODEL_PATH) and os.path.exists(config.SMS_VECTORIZER_PATH):
            self.model = joblib.load(config.SMS_MODEL_PATH)
            self.vectorizer = joblib.load(config.SMS_VECTORIZER_PATH)
        else:
            self.model = None
            self.vectorizer = None

    def is_ready(self) -> bool:
        return self.model is not None and self.vectorizer is not None

    def predict_proba(self, message: str) -> float:
        if not self.is_ready() or not message:
            return 0.0
        X = self.vectorizer.transform([message])
        return float(self.model.predict_proba(X)[0][1])

    def top_contributing_words(self, message: str, top_n: int = 5) -> list:
        """
        Lightweight, non-SHAP explanation used as a fast fallback:
        which words in THIS message have the highest spam log-prob
        weight in the trained Naive Bayes model.
        (The full SHAP-based explanation lives in services/explain_service.py.)
        """
        if not self.is_ready() or not message:
            return []

        feature_names = self.vectorizer.get_feature_names_out()
        X = self.vectorizer.transform([message])
        nonzero_idx = X.nonzero()[1]

        # log P(word | spam) - log P(word | ham) approximates "spamminess"
        spam_log_prob = self.model.feature_log_prob_[1]
        ham_log_prob = self.model.feature_log_prob_[0]

        scored = [
            (feature_names[i], float(spam_log_prob[i] - ham_log_prob[i]))
            for i in nonzero_idx
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [{"word": w, "spam_weight": round(s, 3)} for w, s in scored[:top_n]]


sms_model = SMSModel()