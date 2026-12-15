"""
services/prediction_service.py
The orchestration layer: given a (phone number, optional message,
optional call logs), this combines:

  1. Number-based Random Forest model  (call behavior + report history)
  2. SMS NLP model (TF-IDF + Naive Bayes)   [only if a message is given]
  3. Rule-based call-behavior risk score

into one final spam probability + explanation, and persists a hashed
record of the event.
"""

from config import config
from utils.hashing import hash_phone_number
from services.db_service import db_service
from models.call_behavior import extract_call_features, behavior_risk_score
from models.number_model import number_model
from models.sms_model import sms_model
from services.explain_service import explain_service


def check_number(phone_number: str, message: str = None, call_logs: list = None) -> dict:
    call_logs = call_logs or []
    number_hash = hash_phone_number(phone_number)

    # Persist any newly submitted call logs (hashed number only)
    if call_logs:
        db_service.add_call_logs(number_hash, call_logs)

    # Pull the full call history we have on file for this hashed number
    stored_logs = db_service.get_call_logs(number_hash)
    combined_logs = stored_logs + call_logs if not stored_logs else stored_logs

    profile = db_service.get_number_profile(number_hash)
    call_features = extract_call_features(combined_logs)
    behavior_score = behavior_risk_score(call_features)

    # ---- Number model (RandomForest) ----
    feature_vector = number_model.build_feature_vector(profile, call_features)
    number_model_score = number_model.predict_proba(feature_vector)
    number_model_reasons = explain_service.explain_number_model(feature_vector)

    # ---- SMS model (TF-IDF + Naive Bayes), only if message provided ----
    sms_model_score = None
    sms_model_reasons = []
    if message:
        sms_model_score = sms_model.predict_proba(message)
        sms_model_reasons = explain_service.explain_sms_model(message)

    # ---- Combine into final weighted score ----
    weights_used = {"number_model": config.WEIGHT_NUMBER_MODEL, "behavior": config.WEIGHT_BEHAVIOR}
    weighted_sum = (
        number_model_score * config.WEIGHT_NUMBER_MODEL
        + behavior_score * config.WEIGHT_BEHAVIOR
    )
    weight_total = config.WEIGHT_NUMBER_MODEL + config.WEIGHT_BEHAVIOR

    if sms_model_score is not None:
        weighted_sum += sms_model_score * config.WEIGHT_SMS_MODEL
        weight_total += config.WEIGHT_SMS_MODEL
        weights_used["sms_model"] = config.WEIGHT_SMS_MODEL

    final_score = round(weighted_sum / weight_total, 4) if weight_total else 0.0
    label = "spam" if final_score >= config.SPAM_THRESHOLD else "not_spam"

    reasons = []
    reasons.extend([{"source": "number_behavior_model", **r} for r in number_model_reasons])
    reasons.extend([{"source": "sms_content_model", **r} for r in sms_model_reasons])
    if not reasons:
        reasons.append({
            "source": "system",
            "note": "Not enough history yet for a detailed explanation; "
                    "score is based on limited signals.",
        })

    result = {
        "number_hash": number_hash,
        "label": label,
        "spam_probability": final_score,
        "component_scores": {
            "number_behavior_model": round(number_model_score, 4),
            "sms_content_model": round(sms_model_score, 4) if sms_model_score is not None else None,
            "rule_based_behavior_score": behavior_score,
        },
        "call_behavior_features": call_features,
        "reasons": reasons,
    }

    # Log this check as a report/event for the dashboard trends
    db_service.log_report({
        "number_hash": number_hash,
        "label": label,
        "spam_probability": final_score,
        "source": "check_api",
        "had_message": bool(message),
    })

    return result


def report_number(phone_number: str, is_spam: bool, message: str = None, reporter_note: str = None) -> dict:
    number_hash = hash_phone_number(phone_number)

    db_service.increment_spam_report(number_hash, is_spam)
    db_service.log_report({
        "number_hash": number_hash,
        "label": "spam" if is_spam else "not_spam",
        "spam_probability": 1.0 if is_spam else 0.0,
        "source": "user_report",
        "had_message": bool(message),
        "reporter_note": reporter_note,
    })

    profile = db_service.get_number_profile(number_hash)
    return {
        "number_hash": number_hash,
        "status": "recorded",
        "total_reports": profile.get("total_reports", 0) if profile else 0,
        "spam_reports": profile.get("spam_reports", 0) if profile else 0,
    }