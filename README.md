# Rural Health Screener

A Telegram-based AI health screening assistant for community health workers (CHWs) in rural India. CHWs send a patient photo and symptom description via Telegram. The system analyzes the inputs, generates a diagnosis with urgency classification, produces a PDF referral report, and tracks patient history across visits.

Built for the AI for Good Hackathon 2026.

---

## Demo

**Patient registration and case submission:**

![Patient Registration](images/registration.webp)

**AI analysis result:**

![Analysis Result](images/analysis.webp)

---

## How It Works

1. The CHW registers a new patient using `/newpatient`
2. The CHW sends a photo of the condition and a text or voice description of symptoms
3. The bot runs the inputs through a 7-step LangGraph pipeline — image analysis, symptom synthesis, patient history lookup, diagnosis, urgency classification
4. The CHW receives a structured analysis in their language (Telugu, Hindi, Tamil, or English)
5. The CHW can download a PDF referral report using `/report <patient_id>`

---

## Stack

| Layer | Tool |
|---|---|
| Interface | Telegram Bot (python-telegram-bot) |
| Image Analysis | Groq — Llama 4 Scout (vision) |
| Diagnosis + Translation | Groq — Llama 3.3 70B |
| Voice Transcription | Whisper (runs locally) |
| Agent Orchestration | LangGraph |
| Database | MongoDB Atlas |
| PDF Generation | fpdf2 |

Everything used here is free. No paid APIs.

---

## Commands

| Command | Description |
|---|---|
| `/start` | Welcome message and usage guide |
| `/newpatient` | Register a new patient (name, age, gender, village) |
| `/followup <patient_id>` | Start a follow-up visit for an existing patient |
| `/report <patient_id>` | Download the latest visit as a PDF |
| `/status <patient_id>` | View full visit history for a patient |
| `/pendingfollowups` | List all patients due for follow-up |

---

## Setup

**Requirements:** Python 3.11, ffmpeg installed on your system

1. Clone the repo and create a virtual environment

```bash
git clone https://github.com/yourname/rural-health-screener
cd rural-health-screener
python -m venv venv
venv\Scripts\activate  # Windows
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the root directory

```
TELEGRAM_BOT_TOKEN=your_telegram_bot_token
GROQ_API_KEY=your_groq_api_key
MONGODB_URI=your_mongodb_atlas_connection_string
MONGODB_DB_NAME=rural_health_screener
```

4. Run the bot

```bash
python main.py
```

The bot will be fully functional as long as `main.py` is running on your machine.

---

## Hosting Note

This project is not hosted on a server. Hosting a Telegram bot with local Whisper transcription, LangGraph orchestration, and persistent database connections requires a paid server instance. Running `python main.py` starts the bot locally and it works completely — you can register patients, send photos, receive diagnoses, and download reports through Telegram for as long as the process is running.

---

## Project Structure

```
Rural_Health_Screener/
├── main.py
├── config.py
├── bot/
│   ├── commands.py
│   └── handlers.py
├── pipeline/
│   ├── agent.py
│   ├── vision.py
│   ├── transcriber.py
│   ├── translator.py
│   └── report.py
├── database/
│   └── mongo.py
└── models/
    └── schemas.py
```

---

## API Keys

- Telegram Bot Token — create a bot via @BotFather on Telegram
- Groq API Key — free at console.groq.com (no billing required)
- MongoDB URI — free tier at mongodb.com/atlas (512 MB)