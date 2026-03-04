"""
pipeline/translator.py — Groq-based multilingual response translation.
"""
from __future__ import annotations

import asyncio
import logging

from groq import Groq

import config

logger = logging.getLogger(__name__)

LANGUAGE_NAMES: dict[str, str] = {
    "te": "Telugu",
    "hi": "Hindi",
    "ta": "Tamil",
    "en": "English",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "bn": "Bengali",
}

SUPPORTED_LANGUAGES = set(LANGUAGE_NAMES.keys())

_client = Groq(api_key=config.GROQ_API_KEY)


async def translate_response(text: str, target_language: str) -> str:
    """Translate text into target_language (ISO 639-1). Returns original if 'en' or unsupported."""
    lang_code = target_language.lower()
    if lang_code == "en" or lang_code not in SUPPORTED_LANGUAGES:
        return text

    lang_name = LANGUAGE_NAMES[lang_code]
    prompt = (
        f"Translate the following text accurately into {lang_name}. "
        "Keep any medical terms, numbers, patient IDs, and emoji as-is. "
        "Return ONLY the translated text, no explanations.\n\n"
        f"{text}"
    )

    try:
        response = await asyncio.to_thread(
            _client.chat.completions.create,
            model=config.GROQ_TEXT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=2048,
        )
        translated = response.choices[0].message.content.strip()
        logger.info("Translated to %s (%d chars)", lang_name, len(translated))
        return translated
    except Exception as exc:
        logger.warning("Translation failed (%s): %s — returning original", lang_name, exc)
        return text


async def detect_language(text: str) -> str:
    """Detect ISO 639-1 language code from text. Falls back to 'en'."""
    if not text or len(text) < 5:
        return "en"

    prompt = (
        "Detect the language of the following text. "
        "Reply with ONLY the ISO 639-1 two-letter code (e.g. 'te', 'hi', 'ta', 'en'). "
        "No explanations.\n\n"
        f"{text}"
    )

    try:
        response = await asyncio.to_thread(
            _client.chat.completions.create,
            model=config.GROQ_TEXT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=5,
        )
        code = response.choices[0].message.content.strip().lower()[:2]
        return code if code in SUPPORTED_LANGUAGES else "en"
    except Exception as exc:
        logger.warning("Language detection failed: %s", exc)
        return "en"
