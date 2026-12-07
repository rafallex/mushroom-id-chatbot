# 🍄 Mushroom expert chatbot

A multimodal chatbot that identifies mushrooms from a photo (and an optional question), then answers as a careful mycology assistant. It reads an image, extracts a structured description of the mushroom's visible features, and keeps that description as context for the rest of the conversation — while deliberately refusing to give foraging or edibility advice.

Built for the *Large Language Models* course at Uppsala University (1RT730). It ships with two interchangeable backends, so it runs with or without a paid API.

## What it does

- **Multimodal input** — accepts text, an image, or both. With an image it first asks the model for a strict-JSON description of the mushroom, prints that JSON to the console, and stores it so later questions have context.
- **Streaming answers** — replies stream chunk by chunk in the Gradio UI rather than appearing all at once.
- **Structured extraction** — the per-image JSON is parsed and reused, so the bot reasons over a consistent description instead of re-reading the image every turn.
- **Safety guard** — the system prompt keeps the conversation mushroom-focused and refuses foraging/consumption guidance; calling a poisonous mushroom edible is exactly the failure mode worth designing against.
- **Graceful failure** — streaming is wrapped in try/except, a missing API key raises a clear error instead of a stack trace, and a triggered safety filter is reported rather than crashing the turn.
- **Deterministic decoding** for reproducible answers: `temperature = 0.0` on Gemini, greedy decoding (`do_sample=False`) on Hugging Face.

## Two backends

| File | Backend | Models |
|---|---|---|
| `mushroom_chatbot.py` | Google Gemini | `gemini-flash-latest` by default (native multimodal) |
| `mushroom_chatbot_hf.py` | Hugging Face Inference API | Llama-3.1-8B-Instruct + BLIP image captioning |

The Gemini version sends the image straight to a multimodal model. The Hugging Face version captions the image first and then reasons over the caption — a useful pattern when you have a text LLM and a separate captioner rather than a single vision-language model.

## Running it

**Gemini backend**
```bash
pip install -r requirements.txt
export GOOGLE_API_KEY="your-key"      # Windows: $Env:GOOGLE_API_KEY="your-key"
python mushroom_chatbot.py
```

**Hugging Face backend**
```bash
pip install -r requirements_hf.txt
export HF_TOKEN="your-token"           # free token at huggingface.co/settings/tokens
python mushroom_chatbot_hf.py
```

Either way, open the local Gradio URL it prints and try a mushroom photo. Keys are read from the environment — nothing is hard-coded.

The default Hugging Face text model, Llama 3.1, is gated: accept its license at huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct first, or set `HF_TEXT_MODEL` to an ungated instruct model.

Optional environment variables: `GEMINI_MODEL` and `MODEL_TEMPERATURE` (Gemini backend), `HF_TEXT_MODEL` and `HF_IMAGE_MODEL` (Hugging Face backend).

## Notes and limits

- The Hugging Face path is multimodal *by composition* (caption → reason); swap the caption step for a vision-language endpoint (LLaVA, Qwen2-VL) if you have one.
- Deterministic decoding improves reproducibility but does not guarantee identical text across runs.
- The safety guard is a system-prompt policy, not a moderation layer — a production deployment would add an intent classifier and post-generation filtering.

## License

MIT — see [LICENSE](LICENSE).
