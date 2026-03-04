"""
models/schemas.py — Pydantic v2 data models for the Rural Health Screener.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums / string literals
# ---------------------------------------------------------------------------

UrgencyLevel = Literal["LOW", "MEDIUM", "HIGH", "EMERGENCY"]


# ---------------------------------------------------------------------------
# Visit — embedded in Patient document
# ---------------------------------------------------------------------------

class Visit(BaseModel):
    visit_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    date: datetime = Field(default_factory=datetime.utcnow)
    symptoms_text: str = ""
    image_paths: List[str] = Field(default_factory=list)   # telegram file IDs or local paths
    visual_findings: str = ""
    diagnosis: str = ""
    urgency: UrgencyLevel = "LOW"
    recommended_action: str = ""
    referral_made: bool = False
    follow_up_required: bool = False
    follow_up_in_days: int = 0
    specialist_referral: str = ""
    first_aid_advice: str = ""
    notes: str = ""


# ---------------------------------------------------------------------------
# Patient — top-level document stored in MongoDB
# ---------------------------------------------------------------------------

class Patient(BaseModel):
    patient_id: str                           # e.g. "CHW001-P045"
    name: str
    age: int
    gender: str
    village: str
    language: str = "en"                      # ISO 639-1 code, auto-detected
    chw_telegram_id: str                      # Telegram user_id of the CHW
    visits: List[Visit] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)

    def latest_visit(self) -> Optional[Visit]:
        return self.visits[-1] if self.visits else None

    def visit_count(self) -> int:
        return len(self.visits)


# ---------------------------------------------------------------------------
# DiagnosisResult — output of the LangGraph pipeline
# ---------------------------------------------------------------------------

class DiagnosisResult(BaseModel):
    visual_findings: str = ""
    symptoms_summary: str = ""
    probable_diagnosis: str = ""
    urgency_level: UrgencyLevel = "LOW"
    recommended_action: str = ""
    specialist_referral: str = ""
    first_aid_advice: str = ""
    follow_up_in_days: int = 7


# ---------------------------------------------------------------------------
# Urgency emoji helper
# ---------------------------------------------------------------------------

URGENCY_EMOJI: dict[str, str] = {
    "LOW": "🟢",
    "MEDIUM": "🟡",
    "HIGH": "🔴",
    "EMERGENCY": "🚨",
}
