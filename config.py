"""
config.py — Central configuration loaded from .env
"""
import os
from dotenv import load_dotenv

load_dotenv()

# Telegram
TELEGRAM_BOT_TOKEN: str = os.environ["TELEGRAM_BOT_TOKEN"]

# Groq
GROQ_API_KEY: str = os.environ["GROQ_API_KEY"]

# MongoDB
MONGODB_URI: str = os.environ["MONGODB_URI"]
MONGODB_DB_NAME: str = os.getenv("MONGODB_DB_NAME", "rural_health_screener")

# Whisper
WHISPER_MODEL_SIZE: str = os.getenv("WHISPER_MODEL_SIZE", "base")

# Paths
TMP_DIR: str = os.getenv("TMP_DIR", "/tmp")

# Groq model names
GROQ_VISION_MODEL: str = "meta-llama/llama-4-scout-17b-16e-instruct"
GROQ_TEXT_MODEL: str = "llama-3.3-70b-versatile"
