"""
pipeline/agent.py — LangGraph diagnostic agent using Groq.

StateGraph flow:
  input_router → [image_analyzer →] symptom_synthesizer
               → history_contextualizer
               → diagnosis_agent
               → urgency_classifier
               → report_trigger
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from typing import Optional

from groq import Groq
from langgraph.graph import StateGraph, END
from typing_extensions import TypedDict

import config
from models.schemas import Visit

logger = logging.getLogger(__name__)

_client = Groq(api_key=config.GROQ_API_KEY)

# ---------------------------------------------------------------------------
# Agent State
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    patient_id: str
    image_bytes: Optional[bytes]
    voice_text: Optional[str]
    symptom_text: Optional[str]
    visit_history: Optional[list]
    visual_analysis: Optional[dict]
    symptoms_summary: Optional[str]
    final_diagnosis: Optional[dict]
    language: str
    error: Optional[str]


# ---------------------------------------------------------------------------
# Helper: call Groq text model with retry on 429
# ---------------------------------------------------------------------------

async def _groq(prompt: str, max_retries: int = 3) -> str:
    """Call Groq text model with automatic retry on rate-limit errors."""
    for attempt in range(max_retries):
        try:
            response = await asyncio.to_thread(
                _client.chat.completions.create,
                model=config.GROQ_TEXT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=2048,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            err_str = str(exc)
            is_rate_limit = "429" in err_str or "rate_limit" in err_str.lower()
            if is_rate_limit and attempt < max_retries - 1:
                delay_match = re.search(r"try again in ([\d.]+)s", err_str, re.IGNORECASE)
                wait = float(delay_match.group(1)) if delay_match else (15 * (attempt + 1))
                wait = min(wait, 60)
                logger.warning("Groq rate limit — waiting %.0fs before retry %d/%d", wait, attempt + 1, max_retries)
                await asyncio.sleep(wait)
            else:
                logger.error("Groq call failed: %s", exc)
                raise
    raise RuntimeError("Groq call failed after all retries")


def _extract_json(text: str) -> dict:
    text = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`")
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return json.loads(match.group())
    raise ValueError(f"No JSON found in response: {text[:400]}")


# ---------------------------------------------------------------------------
# Node: input_router
# ---------------------------------------------------------------------------

async def input_router(state: AgentState) -> AgentState:
    has_image = state.get("image_bytes") is not None
    has_voice = bool(state.get("voice_text"))
    has_text = bool(state.get("symptom_text"))

    if not any([has_image, has_voice, has_text]):
        state["error"] = "No inputs provided. Please send a photo, voice note, or text description."
        logger.warning("input_router: no inputs for patient %s", state["patient_id"])
    else:
        logger.info("input_router: patient=%s image=%s voice=%s text=%s",
                    state["patient_id"], has_image, has_voice, has_text)
    return state


# ---------------------------------------------------------------------------
# Node: image_analyzer
# ---------------------------------------------------------------------------

async def image_analyzer(state: AgentState) -> AgentState:
    if not state.get("image_bytes"):
        state["visual_analysis"] = {}
        return state

    from pipeline import vision
    symptom_ctx = state.get("voice_text") or state.get("symptom_text") or ""
    findings = await vision.analyze_image(state["image_bytes"], symptom_ctx)
    state["visual_analysis"] = findings
    logger.info("image_analyzer done — urgency: %s", findings.get("urgency"))
    return state


# ---------------------------------------------------------------------------
# Node: symptom_synthesizer
# ---------------------------------------------------------------------------

async def symptom_synthesizer(state: AgentState) -> AgentState:
    if state.get("error"):
        return state

    parts = []
    if state.get("voice_text"):
        parts.append(f"Voice note (transcribed): {state['voice_text']}")
    if state.get("symptom_text"):
        parts.append(f"Written description: {state['symptom_text']}")
    if state.get("visual_analysis"):
        va = state["visual_analysis"]
        parts.append(f"Image findings: {va.get('visual_findings', '')}")
        if va.get("possible_conditions"):
            parts.append(f"Possible conditions from image: {', '.join(va['possible_conditions'])}")
        if va.get("red_flags"):
            parts.append(f"Red flags observed: {', '.join(va['red_flags'])}")

    if not parts:
        state["symptoms_summary"] = "No symptom information available."
        return state

    combined = "\n".join(parts)
    prompt = (
        "You are a medical assistant summarising patient symptoms for a rural health screener. "
        "Synthesise the following inputs into a clear, concise clinical symptom summary in English "
        "(2-4 sentences). Do NOT diagnose. Just summarise what the patient is experiencing.\n\n"
        f"{combined}"
    )

    try:
        summary = await _groq(prompt)
        state["symptoms_summary"] = summary
        logger.info("symptom_synthesizer: %d chars", len(summary))
    except Exception as exc:
        state["symptoms_summary"] = combined
        logger.warning("symptom_synthesizer fallback: %s", exc)

    return state


# ---------------------------------------------------------------------------
# Node: history_contextualizer
# ---------------------------------------------------------------------------

async def history_contextualizer(state: AgentState) -> AgentState:
    if state.get("error"):
        return state

    from database import mongo
    try:
        visits = await mongo.get_visit_history(state["patient_id"])
        if visits:
            history_lines = [
                f"Visit {i} ({v.date.strftime('%d/%m/%Y')}): "
                f"{v.diagnosis or 'undiagnosed'} — urgency: {v.urgency} — "
                f"referral: {'yes' if v.referral_made else 'no'}"
                for i, v in enumerate(visits[-5:], 1)
            ]
            state["visit_history"] = history_lines
            logger.info("history_contextualizer: %d prior visits loaded", len(visits))
        else:
            state["visit_history"] = []
    except Exception as exc:
        logger.warning("history_contextualizer failed: %s", exc)
        state["visit_history"] = []

    return state


# ---------------------------------------------------------------------------
# Node: diagnosis_agent
# ---------------------------------------------------------------------------

async def diagnosis_agent(state: AgentState) -> AgentState:
    if state.get("error"):
        return state

    history_ctx = (
        "Previous visits:\n" + "\n".join(state.get("visit_history") or [])
        if state.get("visit_history")
        else "No prior visit history."
    )

    # Build image analysis section explicitly so the text LLM has full context
    va = state.get("visual_analysis") or {}
    if va and va.get("visual_findings"):
        image_section = f"""== Image Analysis (by vision model) ==
Visual findings: {va.get('visual_findings', '')}
Possible conditions from image: {', '.join(va.get('possible_conditions', [])) or 'None identified'}
Red flags: {', '.join(va.get('red_flags', [])) or 'None'}
Image urgency: {va.get('urgency', 'LOW')}
Recommended action from image: {va.get('recommended_action', '')}
Specialist needed: {va.get('specialist_needed', '')}
First aid from image: {va.get('first_aid', '')}"""
    else:
        image_section = "== Image Analysis ==\nNo image was provided."

    prompt = f"""You are an expert medical AI assisting rural community health workers in India.
Based on all available information below, provide a clinical assessment.
Always advise professional consultation. Never make a definitive diagnosis.
Respond ONLY with a valid JSON object — no markdown fences, no extra text.

== Patient Information ==
Patient ID: {state['patient_id']}

{image_section}

== Symptoms Summary ==
{state.get('symptoms_summary', 'Not available')}

== Visit History ==
{history_ctx}

== Required JSON Output ==
{{
  "visual_findings": "copy the visual findings from the image analysis section above (verbatim). If no image, write 'No image provided'",
  "symptoms_summary": "concise combined clinical summary",
  "probable_diagnosis": "most likely condition (with uncertainty qualifier)",
  "urgency_level": "LOW|MEDIUM|HIGH|EMERGENCY",
  "recommended_action": "specific action for the CHW to take",
  "specialist_referral": "type of specialist needed",
  "first_aid_advice": "immediate steps the CHW can take",
  "follow_up_in_days": 7
}}

Urgency criteria:
- LOW: routine, follow up within 30 days
- MEDIUM: needs attention within a week, refer to PHC
- HIGH: needs attention within 24-48h, refer to district hospital
- EMERGENCY: immediate transfer, life-threatening signs
"""

    try:
        raw = await _groq(prompt)
        result = _extract_json(raw)

        urgency = result.get("urgency_level", "LOW").upper()
        if urgency not in {"LOW", "MEDIUM", "HIGH", "EMERGENCY"}:
            urgency = "MEDIUM"
        result["urgency_level"] = urgency

        # ALWAYS override visual_findings with the actual vision model output
        # so the text LLM cannot hallucinate "No image provided"
        if va and va.get("visual_findings"):
            result["visual_findings"] = va["visual_findings"]

        # Escalate urgency if vision model found higher urgency
        img_urgency = va.get("urgency", "LOW")
        urgency_rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "EMERGENCY": 3}
        if urgency_rank.get(img_urgency, 0) > urgency_rank.get(urgency, 0):
            result["urgency_level"] = img_urgency
            logger.info("Urgency escalated by image analysis to %s", img_urgency)

        state["final_diagnosis"] = result
        logger.info("diagnosis_agent complete — urgency: %s", result["urgency_level"])
    except Exception as exc:
        logger.error("diagnosis_agent failed: %s", exc)
        # Fallback still uses the real visual findings if available
        state["final_diagnosis"] = {
            "visual_findings": va.get("visual_findings", ""),
            "symptoms_summary": state.get("symptoms_summary", ""),
            "probable_diagnosis": "Unable to determine — please consult a doctor",
            "urgency_level": va.get("urgency", "MEDIUM"),
            "recommended_action": va.get("recommended_action") or "Take the patient to the nearest Primary Health Centre.",
            "specialist_referral": va.get("specialist_needed", "General Physician"),
            "first_aid_advice": va.get("first_aid", "Keep patient calm, ensure hydration."),
            "follow_up_in_days": 7,
        }

    return state


# ---------------------------------------------------------------------------
# Node: urgency_classifier
# ---------------------------------------------------------------------------

async def urgency_classifier(state: AgentState) -> AgentState:
    if state.get("error") or not state.get("final_diagnosis"):
        return state

    diag = state["final_diagnosis"]
    red_flags = state.get("visual_analysis", {}).get("red_flags", [])
    if red_flags and diag.get("urgency_level") == "HIGH":
        diag["urgency_level"] = "EMERGENCY"
        diag["recommended_action"] = (
            "⚠️ EMERGENCY: Red flags detected. Immediate referral to district hospital required. "
            + diag.get("recommended_action", "")
        )
        logger.warning("urgency_classifier escalated to EMERGENCY — red flags: %s", red_flags)

    state["final_diagnosis"] = diag
    return state


# ---------------------------------------------------------------------------
# Node: report_trigger
# ---------------------------------------------------------------------------

async def report_trigger(state: AgentState) -> AgentState:
    if state.get("error") or not state.get("final_diagnosis"):
        return state

    from database import mongo

    diag = state["final_diagnosis"]
    visit = Visit(
        visit_id=str(uuid.uuid4()),
        symptoms_text=(state.get("voice_text") or state.get("symptom_text") or ""),
        visual_findings=diag.get("visual_findings", ""),
        diagnosis=diag.get("probable_diagnosis", ""),
        urgency=diag.get("urgency_level", "LOW"),
        recommended_action=diag.get("recommended_action", ""),
        referral_made=False,
        follow_up_required=diag.get("follow_up_in_days", 0) > 0,
        follow_up_in_days=diag.get("follow_up_in_days", 7),
        specialist_referral=diag.get("specialist_referral", ""),
        first_aid_advice=diag.get("first_aid_advice", ""),
        notes=diag.get("symptoms_summary", ""),
    )

    try:
        await mongo.add_visit(state["patient_id"], visit)
        logger.info("report_trigger: visit %s saved for patient %s", visit.visit_id, state["patient_id"])
    except Exception as exc:
        logger.error("report_trigger: failed to save visit: %s", exc)

    state["_saved_visit"] = visit.model_dump(mode="json")
    return state


# ---------------------------------------------------------------------------
# Routing + Graph
# ---------------------------------------------------------------------------

def route_after_input(state: AgentState) -> str:
    if state.get("error"):
        return END
    return "image_analyzer" if state.get("image_bytes") else "symptom_synthesizer"


def _build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("input_router", input_router)
    builder.add_node("image_analyzer", image_analyzer)
    builder.add_node("symptom_synthesizer", symptom_synthesizer)
    builder.add_node("history_contextualizer", history_contextualizer)
    builder.add_node("diagnosis_agent", diagnosis_agent)
    builder.add_node("urgency_classifier", urgency_classifier)
    builder.add_node("report_trigger", report_trigger)

    builder.set_entry_point("input_router")
    builder.add_conditional_edges(
        "input_router", route_after_input,
        {"image_analyzer": "image_analyzer", "symptom_synthesizer": "symptom_synthesizer", END: END},
    )
    builder.add_edge("image_analyzer", "symptom_synthesizer")
    builder.add_edge("symptom_synthesizer", "history_contextualizer")
    builder.add_edge("history_contextualizer", "diagnosis_agent")
    builder.add_edge("diagnosis_agent", "urgency_classifier")
    builder.add_edge("urgency_classifier", "report_trigger")
    builder.add_edge("report_trigger", END)

    return builder.compile()


diagnostic_graph = _build_graph()


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------

async def run_diagnostic_pipeline(
    patient_id: str,
    image_bytes: Optional[bytes] = None,
    voice_text: Optional[str] = None,
    symptom_text: Optional[str] = None,
    language: str = "en",
) -> AgentState:
    initial_state: AgentState = {
        "patient_id": patient_id,
        "image_bytes": image_bytes,
        "voice_text": voice_text,
        "symptom_text": symptom_text,
        "visit_history": None,
        "visual_analysis": None,
        "symptoms_summary": None,
        "final_diagnosis": None,
        "language": language,
        "error": None,
    }
    return await diagnostic_graph.ainvoke(initial_state)
