"""
Dataset v3, gap filling (2) - write a short description for artifacts that have NONE,
with a vision-language model that looks at the photo and reads the museum's own labels.

Model: Qwen3-VL-2B-Instruct (Alibaba Qwen, Apache-2.0, 2.1 B parameters, fits the RTX 4060's 8 GB).

Three steps (run them all with  python backend/ai_models/fill_descriptions.py ; each step is skipped if already done):

  1. TRAIN  - fine-tune the model with LoRA on artifacts that DO have a real museum description.
              LoRA (Hu et al., 2021) freezes the 2.1 B original weights and trains small extra
              matrices (~0.4% of the size), so it fits on a laptop GPU. 200 artifacts are held out.
  2. TEST   - on the 200 held-out artifacts, compare the ORIGINAL model (zero-shot) with the
              FINE-TUNED one against the real museum descriptions:
                 meaning similarity  = MiniLM cosine between generated and real text (0-1)
                 ROUGE-L             = longest shared word sequence (0-1)
              The better model is used in step 3.
  3. FILL   - generate descriptions for every artifact without one (that has a photo).

Honesty rules (important for the report):
  * the generated text goes into its OWN column, ai_description, never into description;
  * the prompt gives only facts the museum recorded (title, type, culture, material, date) and asks the
    model to describe what is VISIBLE, without inventing history;
  * the app shows it with the label "AI-generated description".

Outputs: results/description_model.txt, results/description_examples.csv,
         data/processed/ai_descriptions.csv (id -> text), column ai_description in artifacts.csv
"""
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "artifacts.csv"
IMAGES = ROOT / "data" / "images"
ADAPTER = ROOT / "data" / "models" / "qwen3vl-museum-lora"
GEN = ROOT / "data" / "processed" / "ai_descriptions.csv"
RESULTS = ROOT / "results"
MODEL = "Qwen/Qwen3-VL-2B-Instruct"
SEED, HOLDOUT, MAX_TRAIN = 42, 200, 6000
EPOCHS, LR, BATCH, ACCUM = 1, 1e-4, 2, 8
MAX_NEW = 90
SYSTEM = "You write short, factual museum catalogue descriptions."


# ====================================================================== data
def has_photo(df):
    return df["id"].map(lambda a: (IMAGES / f"{a}.jpg").exists())


def facts(r) -> str:
    parts = [f"Title: {r['title']}", f"Object type: {r['type']}", f"Culture: {r['culture']}",
             f"Material: {r['material_raw'] if isinstance(r['material_raw'], str) and r['material_raw'] else r['material']}",
             f"Date: {r['date_label'] or r['period']}"]
    return "\n".join(p for p in parts if not p.endswith(("nan", "None", ": ")))


def prompt(r) -> str:
    return (f"Museum record:\n{facts(r)}\n\nWrite a 2-3 sentence description of this object for a museum website. "
            "Describe what it is and what is visible in the photo (shape, decoration, colour, condition). "
            "Use only the facts above and what you can see; do not invent history, names or places.")


def target(desc: str) -> str:
    """Training answer: the first 2-3 sentences of the real description (max ~70 words)."""
    sents = re.split(r"(?<=[.!?])\s+", desc.strip())
    out = ""
    for s in sents:
        if len((out + " " + s).split()) > 70:
            break
        out = (out + " " + s).strip()
    return out or " ".join(desc.split()[:70])


def messages(r, answer=None):
    m = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
         {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt(r)}]}]
    if answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return m


def photo(r):
    return Image.open(IMAGES / f"{r['id']}.jpg").convert("RGB")


def split(df):
    real = df[df["description"].fillna("").str.split().str.len().ge(15) & has_photo(df)]
    hold = real.sample(n=HOLDOUT, random_state=SEED)
    train = real.drop(index=hold.index)
    return train.sample(n=min(MAX_TRAIN, len(train)), random_state=SEED), hold


# ====================================================================== model
def load(adapter=False):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(MODEL)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER)
    return model.eval(), processor


def encode(processor, rows, with_answer):
    texts = [processor.apply_chat_template(messages(r, target(r["description"]) if with_answer else None),
                                           tokenize=False, add_generation_prompt=not with_answer) for r in rows]
    return processor(text=texts, images=[photo(r) for r in rows], return_tensors="pt", padding=True)


@torch.no_grad()
def generate(model, processor, rows):
    batch = encode(processor, rows, with_answer=False).to("cuda")
    out = model.generate(**batch, max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.1)
    texts = processor.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    return [whole_sentences(t) for t in texts]


def whole_sentences(t: str) -> str:
    """The output stops after MAX_NEW tokens, sometimes mid-sentence: keep only complete sentences."""
    t = " ".join(t.split())
    end = max(t.rfind(". "), t.rfind(".") if t.endswith(".") else -1)
    return t[:end + 1] if end > 40 else t


# ====================================================================== 1. train
def train(df):
    from peft import LoraConfig, get_peft_model
    tr, _ = split(df)
    print(f"TRAIN: LoRA fine-tuning on {len(tr):,} artifacts with a real description ({EPOCHS} epoch)")
    model, processor = load()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.print_trainable_parameters()
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    rows = tr.to_dict("records")
    random.Random(SEED).shuffle(rows)
    steps = len(rows) // BATCH
    processor.tokenizer.padding_side = "right"
    t0, losses = time.time(), []
    for step in range(steps):
        chunk = rows[step * BATCH:(step + 1) * BATCH]
        full = encode(processor, chunk, with_answer=True)
        prompt_only = encode(processor, chunk, with_answer=False)
        labels = full["input_ids"].clone()
        for k in range(len(chunk)):                       # learn ONLY the answer, not the prompt
            n_prompt = int(prompt_only["attention_mask"][k].sum())
            labels[k, :n_prompt] = -100
        labels[full["attention_mask"] == 0] = -100
        try:
            out = model(**full.to("cuda"), labels=labels.to("cuda"))
            (out.loss / ACCUM).backward()
            losses.append(out.loss.item())
        except torch.OutOfMemoryError:            # a rare very long example: skip it, free memory, go on
            opt.zero_grad(); torch.cuda.empty_cache()
            print(f"  step {step + 1}: skipped (GPU memory)")
            continue
        if (step + 1) % ACCUM == 0:
            opt.step(); opt.zero_grad()
        if (step + 1) % 100 == 0:
            el = time.time() - t0
            print(f"  step {step + 1}/{steps}  loss {np.mean(losses[-50:]):.3f}  "
                  f"({el / 60:.0f} min, ~{el / (step + 1) * (steps - step - 1) / 60:.0f} min left)")
    ADAPTER.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ADAPTER)
    (ADAPTER / "train_log.json").write_text(json.dumps({"examples": len(rows), "loss": losses}), encoding="utf-8")
    print(f"  saved LoRA adapter -> {ADAPTER.relative_to(ROOT)}")
    del model
    torch.cuda.empty_cache()


# ====================================================================== 2. test
def rouge_l(a: str, b: str) -> float:
    x, y = a.lower().split(), b.lower().split()
    if not x or not y:
        return 0.0
    prev = [0] * (len(y) + 1)
    for i in range(len(x)):
        cur = [0]
        for j in range(len(y)):
            cur.append(prev[j] + 1 if x[i] == y[j] else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    p, r = lcs / len(x), lcs / len(y)
    return 0.0 if lcs == 0 else 2 * p * r / (p + r)


def test(df):
    from sentence_transformers import SentenceTransformer
    _, hold = split(df)
    rows = hold.to_dict("records")
    out = {"real": [target(r["description"]) for r in rows]}
    for name, adapter in [("zero_shot", False), ("fine_tuned", True)]:
        print(f"TEST: generating {len(rows)} held-out descriptions with the {name} model...")
        model, processor = load(adapter)
        out[name] = [t for s in range(0, len(rows), 32) for t in generate(model, processor, rows[s:s + 32])]
        del model
        torch.cuda.empty_cache()
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    real = st.encode(out["real"], normalize_embeddings=True)
    lines = [f"Description model test: {len(rows)} held-out artifacts with a real museum description", ""]
    scores = {}
    for name in ["zero_shot", "fine_tuned"]:
        gen = st.encode(out[name], normalize_embeddings=True)
        sim = (gen * real).sum(1)
        rl = [rouge_l(g, t) for g, t in zip(out[name], out["real"])]
        scores[name] = sim.mean()
        lines.append(f"{name:11}  meaning similarity {sim.mean():.3f}   ROUGE-L {np.mean(rl):.3f}   "
                     f"avg words {np.mean([len(t.split()) for t in out[name]]):.0f}")
    best = max(scores, key=scores.get)
    lines += ["", f"Used for filling: {best}"]
    (RESULTS / "description_model.txt").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame({"id": [r["id"] for r in rows], "title": [r["title"] for r in rows], **out}) \
        .to_csv(RESULTS / "description_examples.csv", index=False)
    print("\n".join(lines))
    return best == "fine_tuned"


# ====================================================================== 3. fill
def fill(df, use_adapter):
    todo = df[df["description"].isna() & has_photo(df)]
    done = pd.read_csv(GEN) if GEN.exists() else pd.DataFrame(columns=["id", "ai_description", "ai_model"])
    todo = todo[~todo["id"].isin(done["id"])]
    name = "Qwen3-VL-2B + LoRA (fine-tuned on museum descriptions)" if use_adapter else "Qwen3-VL-2B (zero-shot)"
    print(f"FILL: {len(todo):,} artifacts without a description ({len(done):,} already done) with {name}")
    model, processor = load(use_adapter)
    rows, t0, new = todo.to_dict("records"), time.time(), []
    for s in range(0, len(rows), 32):
        chunk = rows[s:s + 32]
        for r, text in zip(chunk, generate(model, processor, chunk)):
            new.append({"id": r["id"], "ai_description": text, "ai_model": name})
        if len(new) >= 384 or s + 32 >= len(rows):
            done = pd.concat([done, pd.DataFrame(new)], ignore_index=True)
            done.to_csv(GEN, index=False)
            new = []
            el = time.time() - t0
            print(f"  {min(s + 32, len(rows)):,} / {len(rows):,}  ({el / 60:.0f} min, "
                  f"~{el / (s + 32) * max(0, len(rows) - s - 32) / 60:.0f} min left)")
    df["ai_description"] = df["id"].map(done.set_index("id")["ai_description"])
    df.to_csv(DATA, index=False)
    print(f"  ai_description filled for {df['ai_description'].notna().sum():,} artifacts")


def main():
    assert torch.cuda.is_available(), "This step needs the GPU build of PyTorch."
    torch.manual_seed(SEED)
    df = pd.read_csv(DATA, low_memory=False)
    if not (ADAPTER / "adapter_config.json").exists():
        train(df)
    if (RESULTS / "description_model.txt").exists():
        use = (RESULTS / "description_model.txt").read_text(encoding="utf-8").strip().endswith("fine_tuned")
    else:
        use = test(df)
    if "--no-fill" not in sys.argv:
        fill(df, use)


if __name__ == "__main__":
    main()
