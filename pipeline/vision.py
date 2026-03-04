"""
pipeline/vision.py — Groq multimodal image analysis.

Uses meta-llama/llama-4-scout-17b-16e-instruct via Groq's API.
Image is sent as base64-encoded data URL in the message content.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import re

from groq import Groq

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Groq client (singleton)
# ---------------------------------------------------------------------------

_client = Groq(api_key=config.GROQ_API_KEY)

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert medical AI assistant helping rural community health workers in India. "
    "Analyze the provided medical image carefully. Be specific about visual findings. "
    "Always recommend professional medical consultation. Never make definitive diagnoses. "
    "Respond ONLY with a valid JSON object — no markdown fences, no extra text."
)

USER_PROMPT_TEMPLATE = """Analyze this medical image from a rural patient.
Additional context from health worker: {symptom_text}

Respond ONLY with this exact JSON (no markdown, no extra text):
{{
  "visual_findings": "detailed description of what you see",
  "possible_conditions": ["condition1", "condition2"],
  "red_flags": ["any alarming signs"],
  "urgency": "LOW",
  "recommended_action": "what the health worker should do",
  "specialist_needed": "type of doctor",
  "first_aid": "immediate steps if any"
}}

urgency must be one of: LOW, MEDIUM, HIGH, EMERGENCY."""


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> dict:
    text = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`")
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return json.loads(match.group())
    raise ValueError(f"No JSON found in response:\n{text[:400]}")


def _to_data_url(image_bytes: bytes) -> str:
    """Convert raw image bytes to a base64 data URL (JPEG assumed)."""
    import io
    import PIL.Image

    img = PIL.Image.open(io.BytesIO(image_bytes))
    # Normalise to JPEG for consistent encoding
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def analyze_image(image_bytes: bytes, symptom_text: str = "") -> dict:
    """
    Send image + symptom context to Groq (Llama 4 Scout) and return findings dict.
    """
    data_url = await asyncio.to_thread(_to_data_url, image_bytes)
    prompt_text = USER_PROMPT_TEMPLATE.format(symptom_text=symptom_text or "None provided")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]

    try:
        response = await asyncio.to_thread(
            _client.chat.completions.create,
            model=config.GROQ_VISION_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=1024,
        )
        raw = response.choices[0].message.content.strip()
        findings = _extract_json(raw)

        urgency = findings.get("urgency", "LOW").upper()
        if urgency not in {"LOW", "MEDIUM", "HIGH", "EMERGENCY"}:
            urgency = "MEDIUM"
        findings["urgency"] = urgency
        logger.info("Vision analysis complete — urgency: %s", urgency)
        return findings

    except Exception as exc:
        logger.error("Vision analysis failed: %s", exc)
        return {
            "visual_findings": "Image analysis failed. Please describe symptoms manually.",
            "possible_conditions": [],
            "red_flags": [],
            "urgency": "MEDIUM",
            "recommended_action": "Consult a doctor as soon as possible.",
            "specialist_needed": "General Physician",
            "first_aid": "Keep patient calm and monitor vital signs.",
        }
