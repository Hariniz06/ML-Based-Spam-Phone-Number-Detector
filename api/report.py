"""
api/report.py
POST /api/report

Lets users manually flag a number as spam (or not spam), feeding the
community-reporting signal used by the number model.
"""

from flask import Blueprint, request, jsonify

from utils.validators import require_fields, ValidationError
from services.prediction_service import report_number

report_bp = Blueprint("report", __name__)


@report_bp.route("/api/report", methods=["POST"])
def report():
    payload = request.get_json(silent=True) or {}

    try:
        require_fields(payload, ["phone_number", "is_spam"])
    except ValidationError as e:
        return jsonify({"error": str(e)}), 400

    if not isinstance(payload["is_spam"], bool):
        return jsonify({"error": "'is_spam' must be a boolean"}), 400

    try:
        result = report_number(
            phone_number=payload["phone_number"],
            is_spam=payload["is_spam"],
            message=payload.get("message"),
            reporter_note=payload.get("note"),
        )
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    return jsonify(result), 201