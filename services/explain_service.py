"""
services/explain_service.py
Explainable AI layer. Uses SHAP to turn model outputs into human-readable
"reasons" that get returned in the /api/check response.

- Number model (RandomForest, tabular) -> shap.TreeExplainer (fast, exact)
- SMS model (TF-IDF + Naive Bayes, text) -> shap.Explainer with a text
  masker, which perturbs the message and measures the effect on the
  predicted probability -- works for any black-box text classifier.
"""

import numpy as np
import shap

from models.number_model import number_model, FEATURE_NAMES
from models.sms_model import sms_model


class ExplainService:
    def __init__(self):
        self._tree_explainer = None
        self._text_explainer = None

    # ---------------- Number model (tabular) ----------------

    def _get_tree_explainer(self):
        if self._tree_explainer is None and number_model.is_ready():
            self._tree_explainer = shap.TreeExplainer(number_model.model)
        return self._tree_explainer

    def explain_number_model(self, feature_vector: np.ndarray, top_n: int = 4) -> list:
        """
        Returns the top contributing features for the spam class,
        e.g. [{"feature": "repeated_calls_per_day_max", "impact": 0.18,
                "direction": "increases spam risk"}, ...]
        """
        explainer = self._get_tree_explainer()
        if explainer is None:
            return []

        shap_values = explainer.shap_values(feature_vector)

        # shap_values shape handling: binary classifiers can return either
        # a single array (positive class) or a list [class0, class1].
        if isinstance(shap_values, list):
            spam_shap = shap_values[1][0]
        else:
            spam_shap = shap_values[0]
            if spam_shap.ndim > 1:
                spam_shap = spam_shap[:, 1]

        pairs = list(zip(FEATURE_NAMES, spam_shap.tolist()))
        pairs.sort(key=lambda x: abs(x[1]), reverse=True)

        reasons = []
        for feature, impact in pairs[:top_n]:
            if abs(impact) < 1e-4:
                continue
            reasons.append({
                "feature": feature,
                "impact": round(float(impact), 4),
                "direction": "increases spam risk" if impact > 0 else "decreases spam risk",
            })
        return reasons

    # ---------------- SMS model (text) ----------------

    def _get_text_explainer(self):
        if self._text_explainer is None and sms_model.is_ready():
            def predict_fn(texts):
                X = sms_model.vectorizer.transform(texts)
                return sms_model.model.predict_proba(X)

            masker = shap.maskers.Text(tokenizer=r"\W+")
            self._text_explainer = shap.Explainer(predict_fn, masker, output_names=["ham", "spam"])
        return self._text_explainer

    def explain_sms_model(self, message: str, top_n: int = 5) -> list:
        """
        Returns the words that pushed the message toward "spam", ranked
        by SHAP value. Falls back to the fast Naive-Bayes log-prob
        explanation if SHAP's text explainer isn't available.
        """
        if not message:
            return []

        try:
            explainer = self._get_text_explainer()
            if explainer is None:
                return sms_model.top_contributing_words(message, top_n)

            shap_values = explainer([message])
            tokens = shap_values.data[0]
            values = shap_values.values[0][:, 1]  # contribution toward "spam" class

            pairs = list(zip(tokens, values.tolist()))
            pairs.sort(key=lambda x: abs(x[1]), reverse=True)

            reasons = []
            for token, val in pairs[:top_n]:
                token = token.strip()
                if not token or abs(val) < 1e-4:
                    continue
                reasons.append({
                    "word": token,
                    "impact": round(float(val), 4),
                    "direction": "increases spam risk" if val > 0 else "decreases spam risk",
                })
            return reasons
        except Exception:
            # SHAP's text explainer can be slow/finicky in some environments;
            # degrade gracefully to the NB log-prob explanation.
            return sms_model.top_contributing_words(message, top_n)


explain_service = ExplainService()