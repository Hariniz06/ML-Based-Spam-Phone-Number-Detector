"""
api/dashboard.py
GET /api/dashboard/total-reports
GET /api/dashboard/spam-trends
GET /api/dashboard/top-spam-numbers

Read-only aggregation endpoints for a front-end dashboard. Note that
"top spam numbers" returns HASHES, never raw phone numbers -- that's
the whole point of the privacy-preserving design. A real product would
pair this with a consented "reverse lookup" flow if it needs to show a
number back to the user who originally reported it.
"""

from flask import Blueprint, request, jsonify

from services.db_service import db_service

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/api/dashboard/total-reports", methods=["GET"])
def total_reports():
    return jsonify({"total_reports": db_service.total_reports_count()}), 200


@dashboard_bp.route("/api/dashboard/spam-trends", methods=["GET"])
def spam_trends():
    days = int(request.args.get("days", 30))
    raw = db_service.spam_trends(days=days)

    # Reshape mongo's grouped output into {date: {spam: n, not_spam: n}}
    trends = {}
    for row in raw:
        date = row["_id"]["date"]
        label = row["_id"]["label"]
        trends.setdefault(date, {"spam": 0, "not_spam": 0})
        trends[date][label] = row["count"]

    return jsonify({"days_requested": days, "trends": trends}), 200


@dashboard_bp.route("/api/dashboard/top-spam-numbers", methods=["GET"])
def top_spam_numbers():
    limit = int(request.args.get("limit", 10))
    numbers = db_service.top_spam_numbers(limit=limit)
    return jsonify({"top_spam_numbers": numbers}), 200