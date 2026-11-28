"""
Photo search accuracy: CLIP vs DINOv2 vs both, measured honestly.

Question: a visitor uploads a photo. Is the artifact in our collection, and which one is it?
calibrate_upload.py reached ~68% with CLIP. CLIP was trained to match photos with CAPTIONS, so it is
good at "what kind of thing is this" but not at "is this the SAME object". DINOv2 (Meta, 2023) was
trained by self-supervision on 142 M images and is known to be much better at recognising the same
object instance (it is used for image retrieval and copy detection).

Protocol (no tuning on the test set):
    600 random artifacts with a photo (seed 42) -> 300 VALIDATION + 300 TEST, no overlap
    each photo -> a visitor-like copy (crop, tilt, light, colour, blur; same function as calibrate_upload.py)
    in collection     : the copy is compared with all photos, its own artifact should win
    not in collection : the own artifact is hidden, the best other artifact shows what a stranger scores
    rule              : "found" if best score >= T and best - 2nd best >= G
    T and G are chosen on VALIDATION; the accuracy is REPORTED on TEST only.

Output: data/processed/emb_dino.npy, results/photo_match_experiment.txt
Run:    python backend/ai_models/photo_match_experiment.py
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from build_embeddings import image_path
from calibrate_upload import visitor_copy

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "artifacts.csv"
EMB = ROOT / "data" / "processed"
OUT = ROOT / "results" / "photo_match_experiment.txt"
DINO = "facebook/dinov2-base"
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Dino:
    """DINOv2 photo vector = the [CLS] token, normalised to length 1 (768 numbers)."""

    def __init__(self):
        from transformers import AutoImageProcessor, AutoModel
        self.proc = AutoImageProcessor.from_pretrained(DINO)
        self.model = AutoModel.from_pretrained(DINO, dtype=torch.float16 if DEVICE == "cuda" else torch.float32).to(DEVICE).eval()

    @torch.no_grad()
    def encode(self, images):
        x = self.proc(images=images, return_tensors="pt").to(DEVICE)
        x["pixel_values"] = x["pixel_values"].to(self.model.dtype)
        v = self.model(**x).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy()

    @torch.no_grad()
    def patches(self, images):
        """Patch tokens (one 768-number vector per 14x14 image patch), normalised. Used for local matching."""
        x = self.proc(images=images, return_tensors="pt").to(DEVICE)
        x["pixel_values"] = x["pixel_values"].to(self.model.dtype)
        p = self.model(**x).last_hidden_state[:, 1:]
        return torch.nn.functional.normalize(p.float(), dim=-1)


def build_dino(df, has):
    path = EMB / "emb_dino.npy"
    if path.exists():
        return np.load(path)
    print("Building DINOv2 vectors for every photo...")
    dino, emb = Dino(), np.zeros((len(df), 768), dtype=np.float32)
    rows = np.flatnonzero(has)
    for s in range(0, len(rows), 128):
        chunk = rows[s:s + 128]
        emb[chunk] = dino.encode([Image.open(image_path(df.at[i, "id"])).convert("RGB") for i in chunk])
        if s % 2560 == 0:
            print(f"  {s:,} / {len(rows):,}")
    np.save(path, emb)
    return emb


def scores_for(copies_vec, emb, has, picked):
    """For each copy: (best score, gap, own-is-top) in and out of the collection."""
    S = copies_vec @ emb.T
    S[:, ~has] = -1
    res = []
    for k, i in enumerate(picked):
        s = S[k]
        order = np.argsort(-s)[:3]
        in_best, in_gap, own_top = s[order[0]], s[order[0]] - s[order[1]], order[0] == i
        o = [j for j in order if j != i]
        res.append((in_best, in_gap, own_top, s[o[0]], s[o[0]] - s[o[1]]))
    return np.array(res, dtype=float)


def accuracy(r, t, g):
    found = (r[:, 2] == 1) & (r[:, 0] >= t) & (r[:, 1] >= g)
    rejected = ~((r[:, 3] >= t) & (r[:, 4] >= g))
    return (found.mean() + rejected.mean()) / 2, found.mean(), rejected.mean()


def choose(r):
    best = (0, None)
    for t in np.arange(0.30, 0.99, 0.01):
        for g in np.arange(0.0, 0.10, 0.005):
            a = accuracy(r, t, g)[0]
            if a > best[0]:
                best = (a, (round(t, 3), round(g, 3)))
    return best[1]


def main():
    df = pd.read_csv(DATA, low_memory=False)
    clip = np.load(EMB / "emb_image.npy")
    has = np.abs(clip).sum(1) > 0
    dino_emb = build_dino(df, has)

    rng = random.Random(SEED)
    picked = rng.sample(list(np.flatnonzero(has)), 600)
    val, test = picked[:300], picked[300:]
    copies = {i: visitor_copy(Image.open(image_path(df.at[i, "id"])).convert("RGB"), rng) for i in picked}

    from sentence_transformers import SentenceTransformer
    from build_embeddings import CLIP_MODEL
    clip_model = SentenceTransformer(CLIP_MODEL, device=DEVICE)
    dino = Dino()
    vec = {"CLIP": lambda ids: clip_model.encode([copies[i] for i in ids], batch_size=64, normalize_embeddings=True),
           "DINOv2": lambda ids: np.vstack([dino.encode([copies[i] for i in ids[s:s + 64]]) for s in range(0, len(ids), 64)])}
    lines = ["Photo search: is the uploaded artifact in the collection? (balanced accuracy = (found + rejected) / 2)",
             "T and G chosen on 300 VALIDATION copies; numbers below are on 300 separate TEST copies.", ""]
    results = {}
    for name in ["CLIP", "DINOv2", "CLIP + DINOv2"]:
        def run(ids):
            if name == "CLIP + DINOv2":
                return (scores_for(vec["CLIP"](ids), clip, has, ids) + scores_for(vec["DINOv2"](ids), dino_emb, has, ids)) / 2
            return scores_for(vec[name](ids), clip if name == "CLIP" else dino_emb, has, ids)
        rv, rt = run(val), run(test)
        if name == "CLIP + DINOv2":   # own-is-top must be from the combined score, recompute properly
            rv, rt = combined(vec, clip, dino_emb, has, val), combined(vec, clip, dino_emb, has, test)
        t, g = choose(rv)
        acc, f, rj = accuracy(rt, t, g)
        top1 = rt[:, 2].mean()
        results[name] = (acc, t, g)
        lines.append(f"{name:14} identifies the right artifact (#1) {top1:5.1%} | rule T={t:.2f}, G={g:.3f} -> "
                     f"accuracy {acc:5.1%} (found {f:5.1%}, rejected {rj:5.1%})")
    best = max(results, key=lambda k: results[k][0])
    lines += ["", f"Best: {best} (T={results[best][1]:.2f}, G={results[best][2]:.3f})"]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def combined(vec, clip, dino_emb, has, ids):
    S = (vec["CLIP"](ids) @ clip.T + vec["DINOv2"](ids) @ dino_emb.T) / 2
    S[:, ~has] = -1
    res = []
    for k, i in enumerate(ids):
        s = S[k]
        order = np.argsort(-s)[:3]
        o = [j for j in order if j != i]
        res.append((s[order[0]], s[order[0]] - s[order[1]], order[0] == i, s[o[0]], s[o[0]] - s[o[1]]))
    return np.array(res, dtype=float)


if __name__ == "__main__":
    main()
