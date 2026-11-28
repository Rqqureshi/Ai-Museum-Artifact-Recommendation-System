"""
Choose the "is it in the database?" threshold for photo upload search, with evidence.

Idea:
    A visitor's photo is never the museum's exact photo: it is cropped, tilted,
    darker, blurrier. So we take 300 artifact photos and make "visitor-like"
    copies of them, then ask CLIP two questions:

    1. IN the database:     how similar is the copy to its own artifact?           (should be HIGH)
    2. NOT in the database: pretend the artifact is missing - how similar is the
                            copy to the best OTHER artifact?                       (should be LOWER)

    The best threshold is the one that separates these two groups best.
    The script prints the accuracy for each threshold, for the report.

Run (after build_embeddings.py):  python backend/ai_models/calibrate_upload.py
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

from build_embeddings import CLIP_MODEL, image_path
from recommender import DATA, EMB_IMAGE

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "upload_threshold.csv"
N = 300
SEED = 42


def visitor_copy(img: Image.Image, rng: random.Random) -> Image.Image:
    """Make the photo look like a visitor took it: crop, tilt, light, blur."""
    w, h = img.size
    f = rng.uniform(0.75, 0.95)
    left, top = rng.uniform(0, (1 - f) * w), rng.uniform(0, (1 - f) * h)
    img = img.crop((left, top, left + f * w, top + f * h))
    img = img.rotate(rng.uniform(-8, 8), expand=False, fillcolor=(128, 128, 128))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.7, 1.3))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.8, 1.2))
    return img.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.2)))


def main() -> None:
    from sentence_transformers import SentenceTransformer
    df = pd.read_csv(DATA)
    emb = np.load(EMB_IMAGE)
    has = np.where(np.abs(emb).sum(axis=1) > 0)[0]
    rng = random.Random(SEED)
    picked = rng.sample(list(has), min(N, len(has)))

    model = SentenceTransformer(CLIP_MODEL)
    copies = [visitor_copy(Image.open(image_path(df.at[i, "id"])).convert("RGB"), rng) for i in picked]
    vecs = model.encode(copies, batch_size=32, normalize_embeddings=True)

    own, other = [], []
    for i, v in zip(picked, vecs):
        scores = emb @ v
        own.append(float(scores[i]))               # the artifact IS in the database
        scores[i] = -1
        other.append(float(scores.max()))          # pretend it is NOT: best other artifact

    rows = []
    for t in np.arange(0.70, 0.99, 0.01):
        found_ok = np.mean(np.array(own) >= t)       # real artifacts correctly found
        reject_ok = np.mean(np.array(other) < t)     # missing artifacts correctly "not in database"
        rows.append({"threshold": round(float(t), 2), "found_correctly": round(found_ok, 3),
                     "rejected_correctly": round(reject_ok, 3), "accuracy": round((found_ok + reject_ok) / 2, 3)})
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    table.to_csv(OUT, index=False)
    best = table.loc[table["accuracy"].idxmax()]
    print(f"Own artifact score   : median {np.median(own):.3f} (min {min(own):.3f})")
    print(f"Best OTHER artifact  : median {np.median(other):.3f} (max {max(other):.3f})")
    print(table.to_string(index=False))
    print(f"\nBest threshold alone: {best['threshold']:.2f} -> accuracy {best['accuracy']:.1%}.")

    # ---- Improvement: the "clear winner" rule (like Lowe's ratio test for SIFT matching).
    # Many artifacts look alike (coins, jugs, figurines), so a high score alone is not proof.
    # When the artifact IS in the database, its own photo usually beats the 2nd best by a gap;
    # when it is NOT, the best few "other" artifacts are all about equally close.
    # A photo counts as FOUND only if the #1 result is really its own artifact AND it passes the rule.
    in_top, in_gap, own_is_top, out_top, out_gap = [], [], [], [], []
    for i, v in zip(picked, vecs):
        s = emb @ v
        order = np.argsort(-s)[:3]
        in_top.append(s[order[0]]); in_gap.append(s[order[0]] - s[order[1]]); own_is_top.append(order[0] == i)
        o = [j for j in order if j != i]
        out_top.append(s[o[0]]); out_gap.append(s[o[0]] - s[o[1]])
    in_top, in_gap, own_is_top, out_top, out_gap = map(np.array, (in_top, in_gap, own_is_top, out_top, out_gap))
    print(f"The copy's own artifact is the #1 photo match in {own_is_top.mean():.0%} of cases.")
    rows = []
    for t in np.arange(0.80, 0.97, 0.01):
        for g in np.arange(0.0, 0.051, 0.005):
            found_ok = np.mean(own_is_top & (in_top >= t) & (in_gap >= g))
            reject_ok = np.mean(~((out_top >= t) & (out_gap >= g)))
            rows.append({"threshold": round(float(t), 2), "gap": round(float(g), 3), "found_correctly": round(found_ok, 3),
                         "rejected_correctly": round(reject_ok, 3), "accuracy": round((found_ok + reject_ok) / 2, 3)})
    both = pd.DataFrame(rows)
    both.to_csv(OUT.with_name("upload_threshold_gap.csv"), index=False)
    b = both.loc[both["accuracy"].idxmax()]
    print(f"Best threshold + gap: MATCH_THRESHOLD = {b['threshold']:.2f}, MATCH_GAP = {b['gap']:.3f} -> accuracy {b['accuracy']:.1%} "
          f"(found {b['found_correctly']:.0%}, rejected {b['rejected_correctly']:.0%}).")
    print(f"Put both in recommender.py. Tables saved to {OUT.relative_to(ROOT)} and upload_threshold_gap.csv")


if __name__ == "__main__":
    main()
