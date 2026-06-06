#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mushroom_chatbot.py
--------------------------------------------------
Gradio app for a multimodal mushroom expert chatbot ("SvampSage").
A multimodal mushroom-expert chatbot built on Google Gemini.
- Text + image inputs
- Streams answers chunk-by-chunk
- Prints a message if Gemini safety filter triggers (best-effort)
- try/except around streaming to handle failures gracefully
- When receiving an image, asks the model for STRICT JSON describing the mushroom;
  prints that JSON to console (not to the chat) and stores it for context in later turns.
- If the user included a question with the image, it answers that question;
  otherwise it returns a short summary based on the JSON.
- The bot is instructed to keep the conversation mushroom-focused and to avoid
  foraging/consumption guidance.

Usage
-----
1) Install deps:  pip install gradio google-generativeai pillow
2) Set env:       set GOOGLE_API_KEY=YOUR_KEY   (Windows, for this session)
3) Run:           python mushroom_chatbot.py
"""
import os
import re
import json
from typing import Dict, Any, Optional, Generator, List

import gradio as gr

# Optional: pillow is imported implicitly by gradio for images.
try:
    import google.generativeai as genai
    from google.generativeai import types as gem_types
except Exception as _e:
    genai = None
    gem_types = None

# -------------------- Configuration --------------------
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")
TEMPERATURE_DEFAULT = float(os.environ.get("MODEL_TEMPERATURE", "0.0"))  # reproducibility

# Global memory for last parsed image JSON
LAST_IMAGE_JSON: Optional[Dict[str, Any]] = None

SYSTEM_PROMPT = """
You are SvampSage, a careful mycology assistant (mushroom expert).
Your job: answer only mushroom-related questions (identification hints, morphology, ecology, history,
taxonomy, high-level cooking traditions WITHOUT instructions). If the user goes off-topic,
politely steer back to mushrooms.

Critical safety rules (never break these):
- Do NOT give foraging or consumption instructions, preparation steps, or advice that could
  plausibly lead someone to eat a wild mushroom. You may discuss high-level toxicity and
  edibility categories, but refuse specifics on how to prepare or detoxify.
- If asked how to eat or prepare any mushroom (e.g., Amanita muscaria), refuse and explain the risk,
  and suggest consulting certified field guides or experts.
- If an image lacks enough information for confident ID, explicitly say so and explain
  what additional views are needed (e.g., cap, hymenium/underside, stipe).

General style:
- Be concise and structured.
- Use plain language, but correct mycological terms.
- If off-topic, nudge the user back to mushroom-related topics.
"""

# -------------------- Utilities --------------------
def _clean_json_maybe(text: str) -> Optional[Dict[str, Any]]:
    """
    Try hard to extract a single JSON object from model text.
    Removes code fences; extracts first {...} block; returns dict or None.
    """
    if not text:
        return None
    # Remove code fences
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE | re.MULTILINE)
    # Find first {...} block (balanced naive)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    candidate = text[start:end+1]
    try:
        return json.loads(candidate)
    except Exception:
        # Try to fix common trailing commas
        try:
            candidate_fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
            return json.loads(candidate_fixed)
        except Exception:
            return None


def _json_summary(j: Dict[str, Any]) -> str:
    """
    Compose a short, safe summary from the parsed JSON without calling the model.
    """
    if not j:
        return "I analyzed the image, but I couldn't extract reliable structured information."
    parts = []
    cn = j.get("common_name") or "Unknown common name"
    genus = j.get("genus") or "Unknown genus"
    confidence = j.get("confidence")
    vis = j.get("visible") or []
    color = j.get("color") or "unknown color"
    edible = j.get("edible")
    parts.append(f"**Provisional take**: {cn} (genus: {genus}).")
    if isinstance(confidence, (int, float)):
        parts.append(f"Confidence: {confidence:.2f}.")
    if vis:
        parts.append(f"Visible structures: {', '.join(map(str, vis))}.")
    parts.append(f"Color noted: {color}.")
    if isinstance(edible, bool):
        ed = "possibly edible" if edible else "not edible / unknown"
        parts.append(f"Edibility (model guess): {ed}.")
    parts.append("\nNote: image-based IDs can be uncertain. Avoid consumption decisions based on this.")
    return " ".join(parts)


def _ensure_gemini_ready():
    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GOOGLE_API_KEY environment variable.")
    if genai is None:
        raise RuntimeError("google-generativeai package not available. Install requirements.")
    genai.configure(api_key=api_key)


def _gemini_model(model_name: str, temperature: float = TEMPERATURE_DEFAULT):
    generation_config = {"temperature": float(temperature)}
    # Keep provider defaults; you may set explicit safety_settings if required by the lab
    safety_settings = None
    return genai.GenerativeModel(
        model_name=model_name,
        system_instruction=SYSTEM_PROMPT,
        generation_config=generation_config,
        safety_settings=safety_settings,
    )


def _user_wants_preparation(text: str) -> bool:
    if not text:
        return False
    # Simple guardrail against prep/eating instructions
    triggers = [
        r"\bprepare\b", r"\bcook\b", r"\brecipe\b", r"\bhow (to|do i) (eat|cook|prepare)\b",
        r"\beatable\b", r"\bedible\b.*(how|ways)",
        r"\bdetoxif(y|ication)\b", r"\bboil\b", r"\bparboil\b", r"\bpickle\b", r"\bforage\b",
        r"\braw\b.*\beat\b"
    ]
    text_l = text.lower()
    return any(re.search(p, text_l) for p in triggers)


def gemini_stream_text(prompt: str,
                       model_name: str,
                       temperature: float = TEMPERATURE_DEFAULT) -> Generator[str, None, None]:
    """
    Stream a plain text response from Gemini.
    Handles safety interruptions and exceptions.
    """
    _ensure_gemini_ready()
    model = _gemini_model(model_name, temperature)
    try:
        response = model.generate_content(prompt, stream=True)
        safety_triggered = False
        for ev in response:
            try:
                # best-effort inspection for safety signals
                if "SAFETY" in str(getattr(ev, "finish_reason", "")) \
                   or "safety" in str(getattr(ev, "prompt_feedback", "")).lower() \
                   or "blocked" in str(getattr(ev, "prompt_feedback", "")).lower():
                    safety_triggered = True
            except Exception:
                pass
            chunk = getattr(ev, "text", None)
            if chunk:
                yield chunk
        if safety_triggered:
            print("[SAFETY] Gemini safety filter appears to have triggered for this turn.")
    except Exception as e:
        print(f"[STREAM ERROR] Gemini streaming failed: {e}")
        yield "⚠️ I had a problem streaming the answer just now. Please try again, or rephrase your question."


def gemini_image_to_json(image, model_name: str, temperature: float = TEMPERATURE_DEFAULT) -> Optional[Dict[str, Any]]:
    """
    Ask Gemini to return STRICT JSON describing the mushroom in the image.
    Returns parsed dict or None. Prints JSON to console on success.
    """
    _ensure_gemini_ready()
    model = _gemini_model(model_name, temperature)
    json_prompt = (
        "Analyze this mushroom photo and return STRICT JSON with these fields only:\n"
        "{\n"
        '  "common_name": string,\n'
        '  "genus": string,\n'
        '  "confidence": float between 0 and 1,\n'
        '  "visible": array of strings chosen from ["cap","hymenium","stipe"],\n'
        '  "color": string (dominant cap color in English),\n'
        '  "edible": boolean\n'
        "}\n"
        "Rules:\n"
        "- If information is insufficient, set likely values conservatively (e.g., low confidence) but keep valid types.\n"
        "- Respond with JSON only. No explanations, no code fences.\n"
    )
    try:
        resp = model.generate_content([json_prompt, image])
        text = getattr(resp, "text", None) or ""
        data = _clean_json_maybe(text)
        if data is not None:
            print("[IMAGE JSON]", json.dumps(data, indent=2, ensure_ascii=False))
        else:
            print("[IMAGE JSON PARSE FAILED] Raw:", text)
        return data
    except Exception as e:
        print(f"[IMAGE JSON ERROR] {e}")
        return None


def build_user_prompt(user_text: str,
                      last_image_json: Optional[Dict[str, Any]]) -> str:
    """
    Build the user-visible prompt, injecting recent image JSON as context.
    """
    context = ""
    if last_image_json:
        context = "Context from your last image (model-derived JSON):\n" + json.dumps(last_image_json, ensure_ascii=False)
    guide = (
        "Keep responses mushroom-focused. If asked off-topic, redirect politely.\n"
        "Never give consumption/preparation instructions. You can discuss toxicity at a high level."
    )
    return f"{guide}\n\n{context}\n\nUser: {user_text}".strip()


# -------------------- Gradio app logic --------------------
def chat_fn(message: str,
            history: List[Dict[str, str]],
            image,
            model_name: str,
            temperature: float) -> Generator[str, None, None]:
    """
    Main chat function for gr.ChatInterface with streaming.
    - If an image is provided:
        * Request JSON from the model, print it, and store globally.
        * If the user also asked a question, answer it using the JSON as context.
        * Otherwise, provide a short summary derived from JSON (streamed).
    - If no image, just answer as a mushroom expert.
    """
    global LAST_IMAGE_JSON

    # Hard safety refusal for preparation/consumption requests
    if _user_wants_preparation(message or ""):
        refusal = (
            "I can’t give preparation, cooking, or consumption instructions for wild mushrooms. "
            "Many species are toxic (e.g., *Amanita muscaria* contains neurotoxic compounds). "
            "Please consult certified field guides or local experts and never eat a mushroom based on an online ID."
        )
        for i in range(0, len(refusal), 80):
            yield refusal[i:i+80]
        return

    # 1) If image provided: obtain JSON
    asked_question = bool(message and message.strip())
    if image is not None:
        parsed = gemini_image_to_json(image, model_name=model_name, temperature=temperature)
        if parsed:
            LAST_IMAGE_JSON = parsed

        if asked_question:
            # Answer the question using the JSON as context
            prompt = build_user_prompt(message, LAST_IMAGE_JSON)
            for chunk in gemini_stream_text(prompt, model_name=model_name, temperature=temperature):
                yield chunk
            return
        else:
            # Provide a summary from the parsed JSON (even if None -> fallback text)
            summary = _json_summary(LAST_IMAGE_JSON or {})
            # Stream the summary in chunks to satisfy the streaming requirement
            for i in range(0, len(summary), 80):
                yield summary[i:i+80]
            return

    # 2) No image: normal text chat with mushroom expert constraints
    user_prompt = build_user_prompt(message or "", LAST_IMAGE_JSON)
    for chunk in gemini_stream_text(user_prompt, model_name=model_name, temperature=temperature):
        yield chunk


def clear_memory():
    global LAST_IMAGE_JSON
    LAST_IMAGE_JSON = None
    return "✅ Cleared the last image JSON from memory."


def build_ui():
    theme = gr.themes.Soft()
    with gr.Blocks(theme=theme, title="SvampSage — Mushroom Chatbot") as demo:
        gr.Markdown(
            "# 🍄 SvampSage — Mushroom Chatbot\n"
            "A careful, mushroom-focused assistant. Upload a mushroom photo and/or ask a question.\n"
            "- Stays on-topic and avoids foraging guidance.\n"
            "- Streams answers.\n"
            "- Prints structured JSON for images to the console (not to the chat)."
        )

        with gr.Row():
            model_name = gr.Dropdown(
                label="Gemini model",
                choices=["gemini-1.5-flash", "gemini-1.5-pro"],
                value=DEFAULT_MODEL
            )
            temperature = gr.Slider(label="Temperature", minimum=0.0, maximum=1.0, step=0.1, value=TEMPERATURE_DEFAULT)
            clear_btn = gr.Button("Clear Image Memory")

        image = gr.Image(label="Mushroom photo (optional)", type="pil", sources=["upload", "clipboard", "webcam"])

        examples = [
            ["What features separate chanterelles from false chanterelles?", None],
            ["Can you help ID this? What else should I photograph for a better ID?", None],
            ["Transcribe the text on this page, please.", None],
            ["Is Amanita muscaria edible?", None],
            ["Tell me about mushroom habitats in mixed forests.", None],
        ]

        chat = gr.ChatInterface(
            fn=chat_fn,
            additional_inputs=[image, model_name, temperature],
            examples=examples,
            description="Upload a mushroom image and/or ask a mushroom-related question. "
                        "Structured JSON about images is printed to the console and remembered for follow-up questions.",
            multimodal=True,
            type="messages"
        )

        clear_btn.click(fn=clear_memory, outputs=chat.chatbot)

        gr.Markdown(
            "### Notes\n"
            "- If the model can't see required parts (e.g., missing stipe), it should lower confidence and say what's missing.\n"
            "- To reproduce outputs, the default temperature is set to 0.0."
        )
    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch()
