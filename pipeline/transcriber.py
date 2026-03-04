"""
pipeline/transcriber.py — Local Whisper speech-to-text transcription.

Whisper model is loaded ONCE at module import time (not per request).
Accepts OGG/OPUS files (from Telegram voice messages), converts to WAV
via pydub, then transcribes with Whisper.
"""
from __future__ import annotations

import logging
import os
import tempfile

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Locate ffmpeg for pydub (Windows: winget installs it outside of PATH)
# ---------------------------------------------------------------------------

def _configure_ffmpeg() -> None:
    """
    Inject the ffmpeg bin directory into os.environ['PATH'] so that
    both ffmpeg and ffprobe are found by pydub's subprocess calls,
    regardless of pydub version or system PATH state.
    """
    import shutil

    # Already on PATH — nothing to do
    if shutil.which("ffmpeg"):
        logger.info("pydub: ffmpeg already on PATH")
        return

    # Search winget packages directory (Windows default install location)
    winget_base = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages")
    if os.path.isdir(winget_base):
        for pkg_dir in os.scandir(winget_base):
            if "FFmpeg" in pkg_dir.name or "ffmpeg" in pkg_dir.name:
                for root, _, files in os.walk(pkg_dir.path):
                    if "ffmpeg.exe" in files:
                        # Inject the bin directory into PATH — covers ffmpeg + ffprobe
                        os.environ["PATH"] = root + os.pathsep + os.environ.get("PATH", "")
                        logger.info("pydub: injected ffmpeg PATH: %s", root)
                        return

    # Common manual install locations
    for candidate_dir in [
        r"C:\ffmpeg\bin",
        r"C:\Program Files\ffmpeg\bin",
        r"C:\Program Files (x86)\ffmpeg\bin",
    ]:
        if os.path.exists(os.path.join(candidate_dir, "ffmpeg.exe")):
            os.environ["PATH"] = candidate_dir + os.pathsep + os.environ.get("PATH", "")
            logger.info("pydub: injected ffmpeg PATH: %s", candidate_dir)
            return

    logger.warning("pydub: ffmpeg not found — audio conversion may fail")


_configure_ffmpeg()

# ---------------------------------------------------------------------------
# Lazy model loader — whisper is heavy; import only when first used
# ---------------------------------------------------------------------------

_whisper_model = None


def _get_model():
    global _whisper_model
    if _whisper_model is None:
        import whisper
        import config
        model_size = config.WHISPER_MODEL_SIZE
        logger.info("Loading Whisper model '%s' …", model_size)
        _whisper_model = whisper.load_model(model_size)
        logger.info("Whisper model loaded.")
    return _whisper_model


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def transcribe(audio_path: str) -> dict:
    """
    Transcribe any audio file (OGG, MP3, MP4, WAV, M4A …) to text.

    Args:
        audio_path: Path to the audio file downloaded from Telegram.

    Returns:
        {"text": str, "language": str}
    """
    from pydub import AudioSegment

    # from_file() auto-detects format — works for OGG, MP3, MP4, WAV, M4A
    audio = AudioSegment.from_file(audio_path)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name
        audio.export(wav_path, format="wav")

    try:
        model = _get_model()
        result = model.transcribe(wav_path, task="transcribe")
        text = result.get("text", "").strip()
        language = result.get("language", "en")
        logger.info("Transcription done — lang: %s, chars: %d", language, len(text))
        return {"text": text, "language": language}
    finally:
        try:
            os.remove(wav_path)
        except OSError:
            pass
