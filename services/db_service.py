"""
services/db_service.py
All MongoDB access lives here. No other module should import pymongo
directly -- this keeps the "privacy boundary" in one place: nothing
outside this file (and utils/hashing.py) ever needs to see a raw
phone number.
"""

from datetime import datetime, timezone

from pymongo import MongoClient, ASCENDING, DESCENDING

from config import config


class DBService:
    def __init__(self):
        self.client = MongoClient(config.MONGO_URI)
        self.db = self.client[config.MONGO_DB_NAME]

        self.reports = self.db["reports"]           # one doc per user report / check event
        self.numbers = self.db["number_profiles"]    # aggregated stats per hashed number
        self.call_logs = self.db["call_logs"]         # raw call metadata per hashed number

        self._ensure_indexes()

    def _ensure_indexes(self):
        self.reports.create_index([("number_hash", ASCENDING)])
        self.reports.create_index([("created_at", DESCENDING)])
        self.numbers.create_index([("number_hash", ASCENDING)], unique=True)
        self.call_logs.create_index([("number_hash", ASCENDING)])

    # ---------------- Number profile (aggregated, hashed) ----------------

    def get_number_profile(self, number_hash: str) -> dict | None:
        return self.numbers.find_one({"number_hash": number_hash}, {"_id": 0})

    def upsert_number_profile(self, number_hash: str, updates: dict):
        self.numbers.update_one(
            {"number_hash": number_hash},
            {
                "$set": {**updates, "updated_at": datetime.now(timezone.utc)},
                "$setOnInsert": {"number_hash": number_hash, "created_at": datetime.now(timezone.utc)},
                "$inc": {"total_reports": 1} if updates.get("_increment_reports") else {},
            },
            upsert=True,
        )

    def increment_spam_report(self, number_hash: str, is_spam: bool):
        self.numbers.update_one(
            {"number_hash": number_hash},
            {
                "$inc": {
                    "total_reports": 1,
                    "spam_reports": 1 if is_spam else 0,
                },
                "$set": {"last_reported_at": datetime.now(timezone.utc)},
                "$setOnInsert": {"number_hash": number_hash, "created_at": datetime.now(timezone.utc)},
            },
            upsert=True,
        )

    # ---------------- Call logs (hashed number, no raw PII) ----------------

    def add_call_logs(self, number_hash: str, call_logs: list):
        if not call_logs:
            return
        docs = [
            {
                "number_hash": number_hash,
                "timestamp": entry["timestamp"],
                "duration_seconds": entry["duration_seconds"],
            }
            for entry in call_logs
        ]
        self.call_logs.insert_many(docs)

    def get_call_logs(self, number_hash: str, limit: int = 500) -> list:
        cursor = self.call_logs.find(
            {"number_hash": number_hash}, {"_id": 0}
        ).sort("timestamp", DESCENDING).limit(limit)
        return list(cursor)

    # ---------------- Reports / prediction events ----------------

    def log_report(self, doc: dict):
        doc["created_at"] = datetime.now(timezone.utc)
        self.reports.insert_one(doc)

    # ---------------- Dashboard aggregations ----------------

    def total_reports_count(self) -> int:
        return self.reports.count_documents({})

    def spam_trends(self, days: int = 30) -> list:
        """Daily count of spam vs non-spam predictions/reports."""
        pipeline = [
            {
                "$group": {
                    "_id": {
                        "date": {
                            "$dateToString": {"format": "%Y-%m-%d", "date": "$created_at"}
                        },
                        "label": "$label",
                    },
                    "count": {"$sum": 1},
                }
            },
            {"$sort": {"_id.date": 1}},
        ]
        return list(self.reports.aggregate(pipeline))

    def top_spam_numbers(self, limit: int = 10) -> list:
        cursor = self.numbers.find(
            {"spam_reports": {"$gt": 0}},
            {"_id": 0, "number_hash": 1, "spam_reports": 1, "total_reports": 1},
        ).sort("spam_reports", DESCENDING).limit(limit)
        return list(cursor)


# Singleton instance used across the app
db_service = DBService()