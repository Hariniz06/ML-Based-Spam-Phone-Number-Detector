"""
api/check.py
POST /api/check

Checks whether a phone number (optionally with an SMS message and/or
recent call logs) looks like spam. Returns a spam probability, label,
and SHAP-backed reasons.
"""

from flask import Blueprint, request, jsonify

from utils.validators import require_fields, validate_call_logs, ValidationError
from services.prediction_service import check_number

check_bp = Blueprint("check", __name__)


@check_bp.route("/api/check", methods=["POST"])
def check():
    payload = request.get_json(silent=True) or {}

    try:
        require_fields(payload, ["phone_number"])
        call_logs = validate_call_logs(payload.get("call_logs"))
    except ValidationError as e:
        return jsonify({"error": str(e)}), 400

    try:
        result = check_number(
            phone_number=payload["phone_number"],
            message=payload.get("message"),
            call_logs=call_logs,
        )
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    return jsonify(result), 200