"""
models/call_behavior.py
Turns a raw list of call-log entries into numeric features that feed the
Random Forest model and the rule-based behavior score. This is pure
feature engineering -- no ML here, just statistics.

Each call log entry looks like:
    {"timestamp": "2026-07-20T10:15:00", "duration_seconds": 12}
"""

from collections import Counter
from datetime import datetime


def _parse_ts(ts):
    if isinstance(ts, datetime):
        return ts
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def extract_call_features(call_logs: list) -> dict:
    """
    Compute behavior features from a list of call logs for a single number.

    Returns a dict of features, all numeric, safe to feed straight into
    the RandomForest model or to reason about directly.
    """
    if not call_logs:
        return {
            "call_count": 0,
            "avg_duration_seconds": 0.0,
            "short_call_ratio": 0.0,      # calls under 5s -- classic robocall/hangup pattern
            "repeated_calls_per_day_max": 0,
            "night_call_ratio": 0.0,      # calls between 10pm-6am
            "call_frequency_per_day": 0.0,
        }

    timestamps = [_parse_ts(c["timestamp"]) for c in call_logs]
    durations = [c["duration_seconds"] for c in call_logs]

    call_count = len(call_logs)
    avg_duration = sum(durations) / call_count
    short_calls = sum(1 for d in durations if d < 5)
    short_call_ratio = short_calls / call_count

    night_calls = sum(1 for t in timestamps if t.hour >= 22 or t.hour < 6)
    night_call_ratio = night_calls / call_count

    # Repeated calls: how many times did this number call on the SAME day?
    day_counter = Counter(t.date() for t in timestamps)
    repeated_calls_per_day_max = max(day_counter.values())

    span_days = max((max(timestamps) - min(timestamps)).days, 1)
    call_frequency_per_day = call_count / span_days

    return {
        "call_count": call_count,
        "avg_duration_seconds": round(avg_duration, 2),
        "short_call_ratio": round(short_call_ratio, 3),
        "repeated_calls_per_day_max": repeated_calls_per_day_max,
        "night_call_ratio": round(night_call_ratio, 3),
        "call_frequency_per_day": round(call_frequency_per_day, 3),
    }


def behavior_risk_score(features: dict) -> float:
    """
    A simple, transparent rule-based score in [0, 1] used as ONE input
    signal alongside the ML models (weights configured in config.py).
    Kept rule-based (not a black box) so it doubles as an explainable
    baseline / sanity check on the ML outputs.
    """
    score = 0.0
    score += min(features["call_frequency_per_day"] / 10, 1.0) * 0.35
    score += features["short_call_ratio"] * 0.30
    score += min(features["repeated_calls_per_day_max"] / 8, 1.0) * 0.20
    score += features["night_call_ratio"] * 0.15
    return round(min(score, 1.0), 4)