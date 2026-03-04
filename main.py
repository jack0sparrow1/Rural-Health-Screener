"""
main.py — Entry point for the Rural Health Screener Telegram bot.

Startup sequence:
  1. Load .env
  2. Initialise MongoDB
  3. Pre-load Whisper model (so first voice message doesn't lag)
  4. Build Telegram Application
  5. Register handlers & commands
  6. Start polling
"""
from __future__ import annotations

import logging
import sys

from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    filters,
)

import config

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Startup initialisation
# ---------------------------------------------------------------------------

def _init_database() -> None:
    from database.mongo import init_db
    init_db()
    logger.info("Database initialised.")


def _preload_whisper() -> None:
    """Trigger Whisper model download/load so it's ready for first request."""
    try:
        from pipeline.transcriber import _get_model
        _get_model()
        logger.info("Whisper model preloaded.")
    except Exception as exc:
        logger.warning("Whisper preload failed (non-fatal): %s", exc)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    logger.info("Starting Rural Health Screener Bot…")

    # Initialise services
    _init_database()
    _preload_whisper()

    # Build the Telegram Application
    app = ApplicationBuilder().token(config.TELEGRAM_BOT_TOKEN).build()

    # ---- Register command handlers ----
    from bot.commands import (
        start,
        followup,
        report,
        status,
        pending_followups,
        get_newpatient_handler,
    )
    from bot.handlers import photo_handler, voice_handler, text_handler, audio_handler

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("followup", followup))
    app.add_handler(CommandHandler("report", report))
    app.add_handler(CommandHandler("status", status))
    app.add_handler(CommandHandler("pendingfollowups", pending_followups))

    # /newpatient uses a ConversationHandler (multi-step registration)
    app.add_handler(get_newpatient_handler())

    # ---- Register message handlers ----
    app.add_handler(MessageHandler(filters.PHOTO, photo_handler))
    app.add_handler(MessageHandler(filters.VOICE, voice_handler))
    # Audio files (MP3, M4A, WAV) sent as Audio message or Document
    app.add_handler(MessageHandler(filters.AUDIO, audio_handler))
    app.add_handler(MessageHandler(filters.Document.AUDIO, audio_handler))
    app.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, text_handler)
    )

    logger.info("All handlers registered. Starting polling…")
    app.run_polling(allowed_updates=["message", "edited_message"])


if __name__ == "__main__":
    main()
