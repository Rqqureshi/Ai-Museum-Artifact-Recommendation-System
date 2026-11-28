"""
Write an AI description for ONE artifact (used by the website when a contributor gives none).

Same model and prompt as fill_descriptions.py: Qwen3-VL-2B (zero-shot), which sees the photo and the
contributor's labels and is told to describe only what is visible. The text is stored as
ai_description and always shown as "AI-generated description".

The website starts this as a separate short-lived process, so a fresh GPU connection is used every time
(the long-running web server itself stays on the CPU). Without a usable GPU it runs on the CPU (slower).

Usage:  python backend/ai_models/describe_artifact.py '<json with id, title, type, culture, material, date_label>'
Prints: {"ai_description": "..."}
"""
import json
import sys

import torch

from fill_descriptions import IMAGES, MAX_NEW, MODEL, messages, whole_sentences


def main():
    row = json.loads(sys.argv[1])
    row.setdefault("material_raw", row.get("material", ""))
    row.setdefault("period", "")
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.zeros(1, device=device)            # make sure the GPU really answers
    except Exception:  # noqa: BLE001
        device = "cpu"
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
    text = processor.apply_chat_template(messages(row), tokenize=False, add_generation_prompt=True)
    image = Image.open(IMAGES / f"{row['id']}.jpg").convert("RGB")
    batch = processor(text=[text], images=[image], return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**batch, max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.1)
    answer = processor.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    print(json.dumps({"ai_description": whole_sentences(answer), "device": device}))


if __name__ == "__main__":
    main()
