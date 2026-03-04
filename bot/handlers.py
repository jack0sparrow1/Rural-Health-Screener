"""
bot/handlers.py — Telegram message handlers for photo, voice, and text.

Uses an in-memory `pending_inputs` dict (keyed by chat_id) to accumulate
inputs before triggering the LangGraph diagnostic pipeline.

Flow:
  1. CHW sets active patient via /newpatient or /followup
  2. CHW sends photo → stored in pending_inputs
  3. CHW sends voice note → transcribed, stored in pending_inputs
  4. CHW sends text description → stored in pending_inputs
  5. After any input that makes the state "ready" → run pipeline → respond
"""
from __future__ import annotations

import asyncio
import logging
import os
import tempfile

from telegram import Update
from telegram.ext import ContextTypes

from database import mongo
from models.schemas import DiagnosisResult, URGENCY_EMOJI
from pipeline.agent import run_diagnostic_pipeline
from pipeline.translator import translate_response

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_pending(context: ContextTypes.DEFAULT_TYPE, chat_id: int) -> dict | None:
    """Return pending input state for this chat, or None if no active patient."""
    return context.bot_data.get("pending_inputs", {}).get(chat_id)


def _reset_pending(context: ContextTypes.DEFAULT_TYPE, chat_id: int) -> None:
    """Clear pending inputs for this chat after pipeline runs."""
    pending = context.bot_data.get("pending_inputs", {})
    if chat_id in pending:
        patient_id = pending[chat_id].get("patient_id")
        language = pending[chat_id].get("language", "en")
        # Reset but keep patient_id and language for follow-on interactions
        pending[chat_id] = {
            "patient_id": patient_id,
            "image_bytes": None,
            "voice_text": None,
            "symptom_text": None,
            "language": language,
        }


def _is_ready(pending: dict) -> bool:
    """Pipeline runs when patient_id + at least one input is present."""
    return bool(pending.get("patient_id")) and any([
        pending.get("image_bytes"),
        pending.get("voice_text"),
        pending.get("symptom_text"),
    ])


def _format_diagnosis_message(diag: dict, language: str = "en") -> str:
    """Format the bot response from a final_diagnosis dict."""
    urgency = diag.get("urgency_level", "LOW")
    icon = URGENCY_EMOJI.get(urgency, "")
    return (
        f"✅ *Analysis Complete*\n\n"
        f"🔍 *Findings:* {diag.get('visual_findings', '—')}\n\n"
        f"🩺 *Probable Condition:* {diag.get('probable_diagnosis', '—')}\n"
        f"⚠️ *Urgency:* {icon} {urgency}\n\n"
        f"📋 *Action:* {diag.get('recommended_action', '—')}\n"
        f"💊 *First Aid:* {diag.get('first_aid_advice', '—')}\n"
        f"👨‍⚕️ *Refer to:* {diag.get('specialist_referral', '—')}\n\n"
        f"📁 Type `/report <patient_id>` to get PDF report\n"
        f"📅 *Follow-up in:* {diag.get('follow_up_in_days', 7)} days"
    )


# ---------------------------------------------------------------------------
# Run the pipeline and respond to the CHW
# ---------------------------------------------------------------------------

async def _run_pipeline_and_respond(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    pending: dict,
) -> None:
    chat_id = update.effective_chat.id
    patient_id = pending["patient_id"]
    language = pending.get("language", "en")

    thinking_msg = await update.message.reply_text("🔄 Analysing… please wait.")

    try:
        # Fetch patient to verify it exists
        patient = await mongo.get_patient(patient_id)
        if not patient:
            await thinking_msg.edit_text(
                f"❌ Patient `{patient_id}` not found. Use /newpatient or /followup."
            )
            return

        # Run LangGraph pipeline
        final_state = await run_diagnostic_pipeline(
            patient_id=patient_id,
            image_bytes=pending.get("image_bytes"),
            voice_text=pending.get("voice_text"),
            symptom_text=pending.get("symptom_text"),
            language=language,
        )

        if final_state.get("error"):
            await thinking_msg.edit_text(f"❌ {final_state['error']}")
            return

        diag = final_state.get("final_diagnosis") or {}
        detected_lang = final_state.get("language", language)

        # Update patient language in DB if detected from voice
        if detected_lang != "en" and detected_lang != patient.language:
            pass  # Could update patient.language in DB here if needed

        response_text = _format_diagnosis_message(diag, detected_lang)
        response_text += f"\n\n🆔 *Patient ID:* `{patient_id}`"

        # Translate if CHW speaks a non-English language
        if detected_lang and detected_lang != "en":
            response_text = await translate_response(response_text, detected_lang)

        await thinking_msg.edit_text(response_text, parse_mode="Markdown")

        # Auto-send PDF for EMERGENCY/HIGH urgency
        urgency = diag.get("urgency_level", "LOW")
        if urgency in {"HIGH", "EMERGENCY"}:
            await update.message.reply_text(
                "🚨 High urgency detected — auto-generating PDF report…"
            )
            from bot.commands import report as send_report
            # Simulate a /report command context
            context.args = [patient_id]
            await send_report(update, context)

    except Exception as exc:
        logger.error("Pipeline error for chat %s: %s", chat_id, exc, exc_info=True)
        await thinking_msg.edit_text(
            "❌ Something went wrong during analysis. Please try again or consult a doctor directly."
        )
    finally:
        _reset_pending(context, chat_id)


# ---------------------------------------------------------------------------
# Photo handler
# ---------------------------------------------------------------------------

async def photo_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    pending = _get_pending(context, chat_id)

    if not pending or not pending.get("patient_id"):
        await update.message.reply_text(
            "ℹ️ Please select a patient first:\n"
            "• /newpatient — register new patient\n"
            "• /followup <patient_id> — continue existing patient"
        )
        return

    # Download the best-quality photo (last in array = highest resolution)
    photo = update.message.photo[-1]
    file = await context.bot.get_file(photo.file_id)
    image_bytes = await file.download_as_bytearray()
    pending["image_bytes"] = bytes(image_bytes)

    logger.info("Photo received for chat %s (%d bytes)", chat_id, len(pending["image_bytes"]))
    await update.message.reply_text(
        "📸 Photo received! Now send a voice note or text describing the symptoms."
    )

    # Immediately run if we already have other inputs
    if pending.get("voice_text") or pending.get("symptom_text"):
        await _run_pipeline_and_respond(update, context, pending)


# ---------------------------------------------------------------------------
# Voice handler
# ---------------------------------------------------------------------------

async def voice_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    pending = _get_pending(context, chat_id)

    if not pending or not pending.get("patient_id"):
        await update.message.reply_text(
            "ℹ️ Please select a patient first:\n"
            "• /newpatient — register new patient\n"
            "• /followup <patient_id> — continue existing patient"
        )
        return

    await update.message.reply_text("🎙️ Transcribing voice note…")

    # Download OGG voice file
    voice = update.message.voice
    file = await context.bot.get_file(voice.file_id)
    with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
        ogg_path = tmp.name

    try:
        await file.download_to_drive(ogg_path)

        # Transcribe in thread pool (Whisper is CPU-bound)
        from pipeline.transcriber import transcribe
        result = await asyncio.to_thread(transcribe, ogg_path)
        text = result.get("text", "")
        detected_lang = result.get("language", "en")

        if not text:
            await update.message.reply_text(
                "⚠️ Could not transcribe the voice note. Please try again or type the symptoms."
            )
            return

        pending["voice_text"] = text
        pending["language"] = detected_lang

        logger.info(
            "Voice transcribed for chat %s: lang=%s, %d chars", chat_id, detected_lang, len(text)
        )
        lang_name = {
            "te": "Telugu", "hi": "Hindi", "ta": "Tamil",
            "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi",
            "bn": "Bengali", "en": "English",
        }.get(detected_lang, detected_lang.upper())
        await update.message.reply_text(
            f"🎙️ Voice note transcribed in *{lang_name}* — running analysis…",
            parse_mode="Markdown",
        )

    except Exception as exc:
        logger.error("Voice transcription failed: %s", exc)
        await update.message.reply_text(
            "❌ Voice transcription failed. Please type the symptoms instead."
        )
        return
    finally:
        try:
            os.remove(ogg_path)
        except OSError:
            pass

    # Run pipeline if we have enough info
    if _is_ready(pending):
        await _run_pipeline_and_respond(update, context, pending)
    else:
        await update.message.reply_text(
            "✅ Voice note saved. Send a photo or type more details, or wait — analysis will run when ready."
        )


# ---------------------------------------------------------------------------
# Audio file handler (MP3, M4A, WAV, OGG sent as Audio or Document)
# ---------------------------------------------------------------------------

async def audio_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handles audio messages and audio documents (e.g. MP3 sent as file)."""
    chat_id = update.effective_chat.id
    pending = _get_pending(context, chat_id)

    if not pending or not pending.get("patient_id"):
        await update.message.reply_text(
            "ℹ️ Please select a patient first:\n"
            "• /newpatient — register new patient\n"
            "• /followup <patient_id> — continue existing patient"
        )
        return

    # Determine whether it's an Audio message or a Document
    msg = update.message
    if msg.audio:
        file_id = msg.audio.file_id
        mime = msg.audio.mime_type or "audio/mpeg"
    elif msg.document and (msg.document.mime_type or "").startswith("audio"):
        file_id = msg.document.file_id
        mime = msg.document.mime_type or "audio/mpeg"
    else:
        return  # not an audio file — ignore

    # Pick a sensible suffix from mime type
    ext_map = {
        "audio/mpeg": ".mp3", "audio/mp3": ".mp3",
        "audio/mp4": ".m4a", "audio/m4a": ".m4a",
        "audio/ogg": ".ogg", "audio/wav": ".wav",
        "audio/x-wav": ".wav", "audio/webm": ".webm",
    }
    suffix = ext_map.get(mime, ".mp3")

    await update.message.reply_text("🎵 Audio file received — transcribing…")

    file = await context.bot.get_file(file_id)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        audio_path = tmp.name

    try:
        await file.download_to_drive(audio_path)

        from pipeline.transcriber import transcribe
        result = await asyncio.to_thread(transcribe, audio_path)
        text = result.get("text", "")
        detected_lang = result.get("language", "en")

        if not text:
            await update.message.reply_text(
                "⚠️ Could not transcribe the audio. Please type the symptoms instead."
            )
            return

        pending["voice_text"] = text
        pending["language"] = detected_lang

        logger.info("Audio transcribed for chat %s: lang=%s, %d chars", chat_id, detected_lang, len(text))
        lang_name = {
            "te": "Telugu", "hi": "Hindi", "ta": "Tamil",
            "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi",
            "bn": "Bengali", "en": "English",
        }.get(detected_lang, detected_lang.upper())
        await update.message.reply_text(
            f"🎵 Audio transcribed in *{lang_name}* — running analysis…",
            parse_mode="Markdown",
        )

    except Exception as exc:
        logger.error("Audio transcription failed: %s", exc)
        await update.message.reply_text(
            "❌ Audio transcription failed. Please type the symptoms instead."
        )
        return
    finally:
        try:
            os.remove(audio_path)
        except OSError:
            pass

    if _is_ready(pending):
        await _run_pipeline_and_respond(update, context, pending)
    else:
        await update.message.reply_text(
            "✅ Audio saved. Send a photo or type more details to start the analysis."
        )



async def text_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    text = update.message.text.strip()

    # Skip commands
    if text.startswith("/"):
        return

    pending = _get_pending(context, chat_id)

    if not pending or not pending.get("patient_id"):
        await update.message.reply_text(
            "ℹ️ Please select a patient first:\n"
            "• /newpatient — register new patient\n"
            "• /followup <patient_id> — continue existing patient"
        )
        return

    # Detect language of text (quick heuristic — if not ASCII assume non-English)
    pending["symptom_text"] = text

    logger.info("Text received for chat %s: %d chars", chat_id, len(text))
    await update.message.reply_text("📝 Symptom description received.")

    if _is_ready(pending):
        await _run_pipeline_and_respond(update, context, pending)
    else:
        await update.message.reply_text(
            "✅ Description saved. Send a photo or voice note to start the analysis."
        )
