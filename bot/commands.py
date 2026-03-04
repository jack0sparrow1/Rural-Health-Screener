"""
bot/commands.py — Telegram command handlers.

Commands:
  /start           - Welcome message
  /newpatient      - Start patient registration (ConversationHandler)
  /followup <id>   - Load existing patient for a new visit
  /report <id>     - Generate and send PDF report for latest visit
  /status <id>     - Show visit history summary
  /pendingfollowups - List patients due for follow-up
"""
from __future__ import annotations

import logging
from datetime import datetime

from telegram import Update, ReplyKeyboardMarkup, ReplyKeyboardRemove
from telegram.ext import (
    ContextTypes,
    ConversationHandler,
    CommandHandler,
    MessageHandler,
    filters,
)

from database import mongo
from models.schemas import Patient, URGENCY_EMOJI

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ConversationHandler states for /newpatient
# ---------------------------------------------------------------------------

ASK_NAME, ASK_AGE, ASK_GENDER, ASK_VILLAGE, CONFIRM = range(5)

GENDER_KEYBOARD = [["Male", "Female", "Other"]]


# ---------------------------------------------------------------------------
# /start
# ---------------------------------------------------------------------------

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chw_name = update.effective_user.first_name or "Health Worker"
    msg = (
        f"🏥 *Welcome to Rural Health Screener, {chw_name}!*\n\n"
        "I help you document and analyse patient cases using AI.\n\n"
        "*Commands:*\n"
        "• /newpatient — Register a new patient\n"
        "• /followup [patient\_id] — Record a follow-up visit\n"
        "• /report [patient\_id] — Download PDF report\n"
        "• /status [patient\_id] — View visit history\n"
        "• /pendingfollowups — Show patients needing follow-up\n\n"
        "*To submit a case:*\n"
        "1. Use /followup or /newpatient to select a patient\n"
        "2. Send a *photo* of the condition\n"
        "3. Send a *voice note* or *text* describing symptoms\n"
        "4. Receive AI analysis instantly!\n\n"
        "_Supports Telugu, Hindi, Tamil, English_"
    )
    await update.message.reply_text(msg, parse_mode="Markdown")


# ---------------------------------------------------------------------------
# /newpatient — ConversationHandler
# ---------------------------------------------------------------------------

async def newpatient_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    context.user_data.clear()
    await update.message.reply_text(
        "📋 *New Patient Registration*\n\nWhat is the patient's full name?",
        parse_mode="Markdown",
    )
    return ASK_NAME


async def ask_age(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    name = update.message.text.strip()
    if not name or len(name) < 2:
        await update.message.reply_text("Please enter a valid name.")
        return ASK_NAME
    context.user_data["name"] = name
    await update.message.reply_text(f"Got it — *{name}*.\n\nHow old is the patient? (Enter age in years)", parse_mode="Markdown")
    return ASK_AGE


async def ask_gender(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    try:
        age = int(update.message.text.strip())
        if not 0 < age < 130:
            raise ValueError
    except ValueError:
        await update.message.reply_text("Please enter a valid age (1–129).")
        return ASK_AGE
    context.user_data["age"] = age
    await update.message.reply_text(
        "What is the patient's gender?",
        reply_markup=ReplyKeyboardMarkup(GENDER_KEYBOARD, one_time_keyboard=True, resize_keyboard=True),
    )
    return ASK_GENDER


async def ask_village(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    gender = update.message.text.strip()
    if gender not in {"Male", "Female", "Other"}:
        await update.message.reply_text("Please choose Male, Female, or Other.")
        return ASK_GENDER
    context.user_data["gender"] = gender
    await update.message.reply_text(
        "Which village is the patient from?",
        reply_markup=ReplyKeyboardRemove(),
    )
    return ASK_VILLAGE


async def confirm_patient(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    village = update.message.text.strip()
    if not village:
        await update.message.reply_text("Please enter the village name.")
        return ASK_VILLAGE
    context.user_data["village"] = village

    # Generate patient ID
    chw_id = str(update.effective_user.id)
    existing = await mongo.get_patient_by_chw(chw_id)
    patient_num = len(existing) + 1
    short_chw = chw_id[-4:]
    patient_id = f"CHW{short_chw}-P{patient_num:03d}"

    patient = Patient(
        patient_id=patient_id,
        name=context.user_data["name"],
        age=context.user_data["age"],
        gender=context.user_data["gender"],
        village=context.user_data["village"],
        language="en",
        chw_telegram_id=chw_id,
    )

    try:
        await mongo.create_patient(patient)
    except Exception as exc:
        logger.error("Failed to create patient: %s", exc)
        await update.message.reply_text(
            "❌ Failed to register patient. Please try /newpatient again."
        )
        return ConversationHandler.END

    # Store patient_id in pending inputs so the CHW can start sending photos/voice right away
    context.bot_data.setdefault("pending_inputs", {})[update.effective_chat.id] = {
        "patient_id": patient_id,
        "image_bytes": None,
        "voice_text": None,
        "symptom_text": None,
        "language": "en",
    }

    await update.message.reply_text(
        f"✅ *Patient registered!*\n\n"
        f"🆔 Patient ID: `{patient_id}`\n"
        f"👤 Name: {patient.name}\n"
        f"🎂 Age: {patient.age} | Gender: {patient.gender}\n"
        f"🏘️ Village: {patient.village}\n\n"
        "Now send a *photo*, *voice note*, or *text description* to start the health assessment.",
        parse_mode="Markdown",
    )
    return ConversationHandler.END


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    await update.message.reply_text(
        "Registration cancelled.", reply_markup=ReplyKeyboardRemove()
    )
    return ConversationHandler.END


def get_newpatient_handler() -> ConversationHandler:
    return ConversationHandler(
        entry_points=[CommandHandler("newpatient", newpatient_start)],
        states={
            ASK_NAME: [MessageHandler(filters.TEXT & ~filters.COMMAND, ask_age)],
            ASK_AGE: [MessageHandler(filters.TEXT & ~filters.COMMAND, ask_gender)],
            ASK_GENDER: [MessageHandler(filters.TEXT & ~filters.COMMAND, ask_village)],
            ASK_VILLAGE: [MessageHandler(filters.TEXT & ~filters.COMMAND, confirm_patient)],
        },
        fallbacks=[CommandHandler("cancel", cancel)],
    )


# ---------------------------------------------------------------------------
# /followup <patient_id>
# ---------------------------------------------------------------------------

async def followup(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await update.message.reply_text("Usage: /followup <patient_id>  e.g. /followup CHW1234-P001")
        return

    patient_id = context.args[0].strip()
    patient = await mongo.get_patient(patient_id)

    if not patient:
        await update.message.reply_text(f"❌ Patient `{patient_id}` not found.", parse_mode="Markdown")
        return

    # Set as active patient in pending_inputs
    context.bot_data.setdefault("pending_inputs", {})[update.effective_chat.id] = {
        "patient_id": patient_id,
        "image_bytes": None,
        "voice_text": None,
        "symptom_text": None,
        "language": patient.language,
    }

    prior_count = patient.visit_count()
    last_visit = patient.latest_visit()
    last_info = ""
    if last_visit:
        icon = URGENCY_EMOJI.get(last_visit.urgency, "")
        last_info = (
            f"\n📅 Last visit: {last_visit.date.strftime('%d/%m/%Y')} — "
            f"{last_visit.diagnosis or 'undiagnosed'} {icon} {last_visit.urgency}"
        )

    await update.message.reply_text(
        f"📂 *Follow-up loaded*\n\n"
        f"🆔 {patient_id} | 👤 {patient.name} | 🎂 {patient.age} {patient.gender}\n"
        f"🏘️ {patient.village} | 📊 {prior_count} prior visit(s){last_info}\n\n"
        "Send a *photo*, *voice note*, or *text* to begin analysis.",
        parse_mode="Markdown",
    )


# ---------------------------------------------------------------------------
# /report <patient_id>
# ---------------------------------------------------------------------------

async def report(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await update.message.reply_text("Usage: /report <patient_id>")
        return

    patient_id = context.args[0].strip()
    patient = await mongo.get_patient(patient_id)

    if not patient:
        await update.message.reply_text(f"❌ Patient `{patient_id}` not found.", parse_mode="Markdown")
        return

    visit = patient.latest_visit()
    if not visit:
        await update.message.reply_text(f"No visits recorded for `{patient_id}` yet.", parse_mode="Markdown")
        return

    from models.schemas import DiagnosisResult
    from pipeline.report import generate_report

    diagnosis = DiagnosisResult(
        visual_findings=visit.visual_findings,
        symptoms_summary=visit.notes,
        probable_diagnosis=visit.diagnosis,
        urgency_level=visit.urgency,
        recommended_action=visit.recommended_action,
        specialist_referral=visit.specialist_referral,
        first_aid_advice=visit.first_aid_advice,
        follow_up_in_days=visit.follow_up_in_days,
    )

    await update.message.reply_text("📄 Generating PDF report…")
    try:
        import asyncio
        pdf_path = await asyncio.to_thread(generate_report, patient, visit, diagnosis)
        with open(pdf_path, "rb") as f:
            await update.message.reply_document(
                document=f,
                filename=f"HealthReport_{patient_id}.pdf",
                caption=f"📋 Health Report for {patient.name} ({patient_id})",
            )
        logger.info("PDF report sent for patient %s", patient_id)
    except Exception as exc:
        logger.error("Report generation failed: %s", exc)
        await update.message.reply_text("❌ Failed to generate report. Please try again.")


# ---------------------------------------------------------------------------
# /status <patient_id>
# ---------------------------------------------------------------------------

async def status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await update.message.reply_text("Usage: /status <patient_id>")
        return

    patient_id = context.args[0].strip()
    patient = await mongo.get_patient(patient_id)

    if not patient:
        await update.message.reply_text(f"❌ Patient `{patient_id}` not found.", parse_mode="Markdown")
        return

    if not patient.visits:
        await update.message.reply_text(f"No visits recorded for `{patient_id}`.", parse_mode="Markdown")
        return

    lines = [f"📊 Status: {patient.name} ({patient_id})\n"]
    for i, v in enumerate(patient.visits, 1):
        icon = URGENCY_EMOJI.get(v.urgency, "")
        ref = "Referred" if v.referral_made else "-"
        lines.append(
            f"Visit {i} | {v.date.strftime('%d/%m/%Y')} | "
            f"{v.diagnosis or 'undiagnosed'} | {icon} {v.urgency} | {ref}"
        )

    await update.message.reply_text("\n".join(lines))


# ---------------------------------------------------------------------------
# /pendingfollowups
# ---------------------------------------------------------------------------

async def pending_followups(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    records = await mongo.get_pending_followups()

    if not records:
        await update.message.reply_text("✅ No pending follow-ups!")
        return

    lines = ["📋 Patients Needing Follow-up:\n"]
    for r in records:
        name = r.get("name", "Unknown")
        pid = r.get("patient_id", "")
        village = r.get("village", "")
        count = len(r.get("visits", []))
        lines.append(f"• {pid} — {name} ({village}) — {count} pending visit(s)")

    lines.append("\nUse /followup <patient_id> to open a patient.")
    await update.message.reply_text("\n".join(lines))
