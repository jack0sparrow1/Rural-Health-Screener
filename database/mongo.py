"""
database/mongo.py — MongoDB CRUD operations for the Rural Health Screener.

Uses synchronous pymongo wrapped in asyncio.to_thread where called from
async bot handlers, keeping the event loop non-blocking.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Optional

from bson import ObjectId
from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.collection import Collection

import config
from models.schemas import Patient, Visit

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level client (initialised once in main.py)
# ---------------------------------------------------------------------------

_client: Optional[MongoClient] = None
_collection: Optional[Collection] = None


def init_db() -> None:
    """Call once at startup to initialise the MongoDB connection."""
    global _client, _collection
    _client = MongoClient(config.MONGODB_URI)
    db = _client[config.MONGODB_DB_NAME]
    _collection = db["patients"]
    # Indexes for fast lookups
    _collection.create_index("patient_id", unique=True)
    _collection.create_index("chw_telegram_id")
    logger.info("MongoDB connected — database: %s", config.MONGODB_DB_NAME)


def _col() -> Collection:
    if _collection is None:
        raise RuntimeError("Database not initialised. Call init_db() first.")
    return _collection


def _fix_id(doc: dict) -> dict:
    """Convert ObjectId → str so Pydantic can handle the document."""
    if doc and "_id" in doc:
        doc["_id"] = str(doc["_id"])
    return doc


# ---------------------------------------------------------------------------
# Sync helpers (these run in a thread pool via asyncio.to_thread)
# ---------------------------------------------------------------------------

def _create_patient_sync(patient_data: dict) -> str:
    result = _col().insert_one(patient_data)
    return str(result.inserted_id)


def _get_patient_sync(patient_id: str) -> Optional[dict]:
    doc = _col().find_one({"patient_id": patient_id})
    return _fix_id(doc) if doc else None


def _get_patient_by_chw_sync(chw_telegram_id: str) -> list[dict]:
    docs = list(_col().find({"chw_telegram_id": chw_telegram_id}))
    return [_fix_id(d) for d in docs]


def _add_visit_sync(patient_id: str, visit_data: dict) -> bool:
    result = _col().update_one(
        {"patient_id": patient_id},
        {"$push": {"visits": visit_data}},
    )
    return result.modified_count > 0


def _get_visit_history_sync(patient_id: str) -> list[dict]:
    doc = _col().find_one({"patient_id": patient_id}, {"visits": 1})
    if not doc:
        return []
    visits = doc.get("visits", [])
    return sorted(visits, key=lambda v: v.get("date", datetime.min))


def _update_referral_status_sync(patient_id: str, visit_id: str, status: bool) -> bool:
    result = _col().update_one(
        {"patient_id": patient_id, "visits.visit_id": visit_id},
        {"$set": {"visits.$.referral_made": status}},
    )
    return result.modified_count > 0


def _get_pending_followups_sync() -> list[dict]:
    """Return patients that have at least one visit needing follow-up."""
    pipeline = [
        {"$match": {"visits": {"$elemMatch": {"follow_up_required": True, "referral_made": False}}}},
        {"$project": {
            "patient_id": 1,
            "name": 1,
            "village": 1,
            "chw_telegram_id": 1,
            "visits": {
                "$filter": {
                    "input": "$visits",
                    "as": "v",
                    "cond": {
                        "$and": [
                            {"$eq": ["$$v.follow_up_required", True]},
                            {"$eq": ["$$v.referral_made", False]},
                        ]
                    },
                }
            },
        }},
    ]
    docs = list(_col().aggregate(pipeline))
    return [_fix_id(d) for d in docs]


# ---------------------------------------------------------------------------
# Async public API
# ---------------------------------------------------------------------------

async def create_patient(patient: Patient) -> str:
    data = patient.model_dump(mode="json")
    return await asyncio.to_thread(_create_patient_sync, data)


async def get_patient(patient_id: str) -> Optional[Patient]:
    doc = await asyncio.to_thread(_get_patient_sync, patient_id)
    return Patient(**doc) if doc else None


async def get_patient_by_chw(chw_telegram_id: str) -> list[Patient]:
    docs = await asyncio.to_thread(_get_patient_by_chw_sync, str(chw_telegram_id))
    return [Patient(**d) for d in docs]


async def add_visit(patient_id: str, visit: Visit) -> bool:
    data = visit.model_dump(mode="json")
    return await asyncio.to_thread(_add_visit_sync, patient_id, data)


async def get_visit_history(patient_id: str) -> list[Visit]:
    raw = await asyncio.to_thread(_get_visit_history_sync, patient_id)
    return [Visit(**v) for v in raw]


async def update_referral_status(patient_id: str, visit_id: str, status: bool = True) -> bool:
    return await asyncio.to_thread(_update_referral_status_sync, patient_id, visit_id, status)


async def get_pending_followups() -> list[dict]:
    return await asyncio.to_thread(_get_pending_followups_sync)
