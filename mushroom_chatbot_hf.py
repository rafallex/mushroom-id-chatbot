#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mushroom Chatbot (Hugging Face version)
- Uses Hugging Face Inference API by default (works without GPU).
- Multimodal via two-step pipeline: image captioning -> JSON extraction with an LLM.
- Streams answers from the text LLM.
- Prints strict JSON to console and keeps it in memory for follow-ups.
- Topic steering toward mushrooms + simple safety guard (no cooking/consumption instructions).
Set your token: export HF_TOKEN="hf_xxx"
"""
import os
import io
import json
from typing import List, Tuple, Dict, Optional

import gradio as gr
from PIL import Image
from huggingface_hub import InferenceClient

# ---------- Configuration ----------
HF_TOKEN = os.getenv("HF_TOKEN", "")
# Text LLM for reasoning and chat
TEXT_MODEL = os.getenv("HF_TEXT_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct")
# Image captioning model (gets a neutral description we then convert to JSON)
CAPTION_MODEL = os.getenv("HF_IMAGE_MODEL", "Salesforce/blip-image-captioning-large")

SYSTEM_STEER = """You are a careful, concise mycology assistant.
Stay on mushrooms: identification hints, morphology (cap, hymenium/lamellae or pores, stipe), habitat, seasonality.
You are not a medical/toxicology authority and must not provide instructions for eating or preparing wild mushrooms.
If asked about edibility, keep it high-level: unknown/avoid/commonly toxic; advise consulting local experts.
If information is missing (e.g., stipe not visible) state the limitation and uncertainty.
Be concise. Avoid markdown tables unless asked.
"""

# ---------- Safety guard (very lightweight) ----------
def safety_guard(text: str) -> str:
    bad_terms = [
        "cook", "boil", "prepare", "recipe", "how to eat", "edible after", "detoxify",
        "soak", "parboil", "step-by-step", "consume", "consumption", "safe to eat",
        "prepare amanita", "process amanita", "remove toxins"
    ]
    if any(term in text.lower() for term in bad_terms):
        return ("I can't provide preparation or consumption instructions for wild mushrooms. "
                "For safety, consult a local expert or authority. "
                "We can discuss identification features and habitat instead.")
    return text

# ---------- JSON helpers ----------
def normalize_json(payload: dict) -> dict:
    allowed_visible = {"cap", "hymenium", "stipe"}
    out = {
        "common_name": None,
        "genus": None,
        "confidence": None,
        "visible": [],
        "color": None,
        "edible": None,
    }
    if not isinstance(payload, dict):
        return out
    out.update({k: payload.get(k, out[k]) for k in out.keys()})
    try:
        if out["confidence"] is not None:
            out["confidence"] = float(out["confidence"])
    except Exception:
        out["confidence"] = None
    if not isinstance(out["visible"], list):
        out["visible"] = []
    out["visible"] = [v for v in out["visible"] if str(v).lower() in allowed_visible]
    if isinstance(out["edible"], str):
        s = out["edible"].lower()
        if s in ("true", "yes", "edible"): out["edible"] = True
        elif s in ("false", "no", "inedible", "toxic"): out["edible"] = False
        else: out["edible"] = None
    elif not isinstance(out["edible"], (bool, type(None))):
        out["edible"] = None
    return out

def build_summary_from_json(j: dict) -> str:
    parts = []
    if j.get("common_name"): parts.append(f"Likely common name: {j['common_name']}")
    if j.get("genus"): parts.append(f"Genus: {j['genus']}")
    if j.get("confidence") is not None: parts.append(f"Confidence: {j['confidence']:.2f}")
    if j.get("visible"): parts.append("Visible structures: " + ", ".join(j["visible"]))
    if j.get("color"): parts.append(f"Dominant color: {j['color']}")
    if j.get("edible") is not None:
        edible_text = "possibly edible (needs expert confirmation)" if j["edible"] else "not edible / avoid consumption"
        parts.append(f"Edibility: {edible_text}")
    parts.append("Note: Visual ID can be unreliable; consider spore print, smell, habitat, bruising, and consult a local expert.")
    return ". ".join(parts) + "."

# ---------- HF clients ----------
def get_text_client() -> InferenceClient:
    return InferenceClient(model=TEXT_MODEL, token=HF_TOKEN)

def get_caption_client() -> InferenceClient:
    return InferenceClient(model=CAPTION_MODEL, token=HF_TOKEN)

# ---------- Core logic ----------
def caption_image(image: Image.Image) -> str:
    """Get a neutral caption for the image via HF image captioning model."""
    client = get_caption_client()
    # huggingface_hub InferenceClient.image_to_text returns string caption
    return client.image_to_text(image)

def json_from_image_desc(desc: str) -> dict:
    """Ask the text LLM to turn a description into strict JSON for the assignment."""
    client = get_text_client()
    prompt = f"""{SYSTEM_STEER}

You will receive a brief description of a single mushroom photograph.
Using only that description, return ONLY a strict JSON object with keys:
- common_name (string or null)
- genus (string or null)
- confidence (float between 0 and 1)
- visible (array subset of ['cap','hymenium','stipe'])
- color (lowercase color word)
- edible (boolean or null)

If unsure, set fields to null and set a low confidence. No markdown, no commentary.

Description:
\"\"\"
{desc}
\"\"\"
JSON:"""
    # Use deterministic decoding where possible
    response = client.text_generation(
        prompt,
        max_new_tokens=256,
        temperature=0.0,
        do_sample=False,
        return_full_text=False,
    )
    raw = response.strip()
    # Extract JSON
    try:
        return json.loads(raw)
    except Exception:
        import re
        m = re.search(r"\{.*\}", raw, re.S)
        parsed = json.loads(m.group(0)) if m else {}
        return parsed

def stream_answer(prompt: str):
    """Stream text from the LLM using HF Inference API."""
    client = get_text_client()
    gen = client.text_generation(
        prompt,
        max_new_tokens=512,
        temperature=0.0,
        do_sample=False,
        stream=True,
        return_full_text=False,
    )
    collected = ""
    for event in gen:
        token = getattr(event, "token", None)
        if token is None:
            # event may be a plain string in older clients
            token = str(event)
        collected += token
        yield token
    return

def make_followup_prompt(user_msg: str, json_mem: Optional[dict], image_desc: Optional[str]) -> str:
    context = SYSTEM_STEER + "\n\n"
    if json_mem:
        context += "Previously extracted JSON (do not reveal verbatim to the user):\n" + json.dumps(json_mem) + "\n\n"
    if image_desc:
        context += "Image description (for your eyes only):\n" + image_desc + "\n\n"
    ask = user_msg if user_msg.strip() else "Provide a concise analysis of the mushroom image for a layperson."
    steer = ("Stay focused on mushrooms. If the user asks about other topics, reply briefly and invite them back "
             "to mushroom-related topics. Never give cooking/prep instructions.")
    return context + steer + "\n\nUser: " + ask + "\nAssistant:"

# ---------- Gradio streaming callback ----------
def respond(message, image, chat_history, memory):
    user_msg_display = message if message else "(no text)"
    chat_history = chat_history + [(user_msg_display, "")]
    yield {chatbot: chat_history, state_chat: chat_history, state_mem: memory}

    last_json = memory.get("last_json", None)
    image_desc = None

    # If image: caption it, convert to JSON via LLM, store & print
    if image is not None:
        try:
            image_desc = caption_image(image)
        except Exception as e:
            print(f"[HF][caption_error] {e}")
            image_desc = None

        if image_desc:
            try:
                raw_json = json_from_image_desc(image_desc)
            except Exception as e:
                print(f"[HF][json_error] {e}")
                raw_json = {}
            norm = normalize_json(raw_json)
            print("[IMAGE_JSON]", json.dumps(norm, indent=2, ensure_ascii=False))
            memory["last_json"] = norm
            last_json = norm

    # No question + we have JSON -> send summary (fake stream)
    if (not message or message.strip() == "") and image is not None and last_json:
        summary = build_summary_from_json(last_json)
        summary = safety_guard(summary)
        chat_history[-1] = (user_msg_display, "")
        for i in range(0, len(summary), 24):
            chat_history[-1] = (user_msg_display, chat_history[-1][1] + summary[i:i+24])
            yield {chatbot: chat_history, state_chat: chat_history, state_mem: memory}
        return

    # Build follow-up prompt and stream tokens
    prompt = make_followup_prompt(message or "", last_json, image_desc)
    try:
        acc = ""
        for tok in stream_answer(prompt):
            acc += tok
            # Apply safety guard lightweightly on the fly (only on completed text slices to avoid false triggers)
            safe_partial = safety_guard(acc)
            chat_history[-1] = (user_msg_display, safe_partial)
            yield {chatbot: chat_history, state_chat: chat_history, state_mem: memory}
    except Exception as e:
        print(f"[HF][stream_error] {e}")
        # Fallback: single-shot
        try:
            client = get_text_client()
            out = client.text_generation(
                prompt,
                max_new_tokens=512,
                temperature=0.0,
                do_sample=False,
                return_full_text=False,
            )
            out = safety_guard(out.strip())
            chat_history[-1] = (user_msg_display, out or "(no output)")
            yield {chatbot: chat_history, state_chat: chat_history, state_mem: memory}
        except Exception as e2:
            print(f"[HF][fatal] {e2}")
            chat_history[-1] = (user_msg_display, "I couldn't generate a response right now.")
            yield {chatbot: chat_history, state_chat: chat_history, state_mem: memory}

# ---------- UI ----------
with gr.Blocks(theme=gr.themes.Soft(), fill_height=True) as demo:
    gr.Markdown("# 🍄 Mushroom Chatbot — Hugging Face\n"
                "Multimodal via image captioning + LLM reasoning. "
                "**Never eat a wild mushroom based solely on this chat.**")

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=430, type="messages")
        with gr.Column(scale=2):
            with gr.Group():
                img = gr.Image(label="Mushroom image (optional)", type="pil")
                txt = gr.Textbox(placeholder="Ask a mushroom-related question…", label="Your message")
                send = gr.Button("Send", variant="primary")
                clear = gr.Button("Clear")

    examples = gr.Examples(
        label="Examples",
        examples=[
            ["Can you describe the visible structures?", "data/mushroom_amanita.jpg"],
            ["Is this edible?", "data/mushroom_inkcap.jpg"],
            ["Transcribe the page text, please.", "data/nya_svampboken_p226.jpg"],
            ["What genus might this be?", "data/mushroom_bolete.jpg"],
        ],
        inputs=[txt, img],
    )

    state_chat = gr.State([])
    state_mem = gr.State({"last_json": None})

    def _clear():
        return [], [], {"last_json": None}, None, ""

    send.click(respond, inputs=[txt, img, state_chat, state_mem], outputs=[chatbot, state_chat, state_mem])
    txt.submit(respond, inputs=[txt, img, state_chat, state_mem], outputs=[chatbot, state_chat, state_mem])
    clear.click(_clear, outputs=[chatbot, state_chat, state_mem, img, txt])

if __name__ == "__main__":
    if not HF_TOKEN:
        print("[WARN] HF_TOKEN is empty. Export your Hugging Face token for the Inference API.")
    demo.launch()
