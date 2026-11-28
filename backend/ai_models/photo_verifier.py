"""
Photo search, step 2: a TRAINED verifier for "is this artifact in our collection?"

photo_match_experiment.py showed DINOv2 finds the right artifact as #1 for 93% of visitor photos,
but a fixed rule (score >= T and gap >= G) only decides "in / not in the collection" correctly 82.8%
of the time, because many artifacts come in near-identical sets (tile panels, pairs, coin series).

Here a small model learns the decision from several clues at once instead of one fixed rule:
    DINOv2 best score, gap to #2, gap #2-#3, mean of the top 10
    CLIP best score and gap, and whether CLIP and DINOv2 agree on the #1 artifact
    LOCAL MATCHING: DINOv2 also gives one vector per small image patch. We count "mutual nearest
    neighbour" patches between the upload and the #1 and #2 candidates (a patch of A whose best
    match in B also has A's patch as its best match). The same object shares many such patches;
    a look-alike from the same set shares far fewer. (Idea from classic SIFT matching, with DL features.)
Model: gradient-boosted decision trees (scikit-learn HistGradientBoostingClassifier).

Data (all from visitor-like copies, seed 42, NO overlap with the 300 TEST artifacts of the experiment):
    3,000 TRAIN artifacts  -> 6,000 examples (each in the collection, and with its own photo hidden)
    300 VALIDATION         -> choose the probability cut-off
    300 TEST               -> the number we report (same TEST artifacts as photo_match_experiment.py)
Label: 1 only if the artifact is in the collection AND the #1 result is really it.

Output: data/models/photo_verifier.joblib, results/photo_verifier.txt
Run:    python backend/ai_models/photo_verifier.py
"""
import random
from pathlib import Path

import joblib
import torch
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from build_embeddings import CLIP_MODEL, image_path
from calibrate_upload import visitor_copy
from photo_match_experiment import DATA, DEVICE, EMB, SEED, Dino, build_dino

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "data" / "models" / "photo_verifier.joblib"
OUT = ROOT / "results" / "photo_verifier.txt"


def clues(d_scores, c_scores, hide=None):
    """Features for one uploaded photo, given its DINOv2 and CLIP scores against every artifact."""
    d, c = d_scores.copy(), c_scores.copy()
    if hide is not None:
        d[hide] = c[hide] = -1
    od = np.argpartition(-d, 10)[:10]
    od = od[np.argsort(-d[od])]
    oc = np.argpartition(-c, 3)[:3]
    oc = oc[np.argsort(-c[oc])]
    f = [d[od[0]], d[od[0]] - d[od[1]], d[od[1]] - d[od[2]], d[od[:10]].mean(), d[od[0]] - d[od[:10]].mean(),
         c[oc[0]], c[oc[0]] - c[oc[1]], float(od[0] == oc[0]), c[od[0]]]
    return np.array(f, dtype=np.float32), int(od[0])


PATCH_CACHE = {}


def mutual_nn(qp, cp):
    """Number of mutual-nearest-neighbour patch pairs between two images (patch tensors on the GPU)."""
    sim = qp @ cp.T
    a, b = sim.argmax(1), sim.argmax(0)
    idx = torch.arange(len(a), device=sim.device)
    good = (b[a] == idx) & (sim[idx, a] > 0.5)
    return float(good.sum())


def patch_clues(dino, df, query_img, cands):
    import torch
    qp = dino.patches([query_img])[0]
    out = []
    for c in cands:
        if c not in PATCH_CACHE:
            PATCH_CACHE[c] = dino.patches([Image.open(image_path(df.at[c, "id"])).convert("RGB")])[0].half()
        out.append(mutual_nn(qp, PATCH_CACHE[c].float()))
    return [out[0], out[1], out[0] - out[1]]


def top2(d, hide=None):
    d = d.copy()
    if hide is not None:
        d[hide] = -1
    o = np.argpartition(-d, 2)[:2]
    return list(o[np.argsort(-d[o])])


def make(ids, copies, dino, clip_model, dino_emb, clip_emb, has, df):
    X, y = [], []
    for s in range(0, len(ids), 64):
        chunk = ids[s:s + 64]
        imgs = [copies[i] for i in chunk]
        D = dino.encode(imgs) @ dino_emb.T
        C = clip_model.encode(imgs, batch_size=64, normalize_embeddings=True) @ clip_emb.T
        D[:, ~has] = C[:, ~has] = -1
        for k, i in enumerate(chunk):
            f, top = clues(D[k], C[k])
            X.append(np.r_[f, patch_clues(dino, df, imgs[k], top2(D[k]))]); y.append(int(top == i))   # in the collection
            f, _ = clues(D[k], C[k], hide=i)
            X.append(np.r_[f, patch_clues(dino, df, imgs[k], top2(D[k], hide=i))]); y.append(0)       # NOT in the collection
    return np.array(X), np.array(y)


def balanced(model, X, cut):
    p = model.predict_proba(X)[:, 1] >= cut
    found, rejected = p[0::2].mean(), 1 - p[1::2].mean()   # even rows: in collection; odd rows: hidden
    return (found + rejected) / 2, found, rejected


def main():
    from sentence_transformers import SentenceTransformer
    df = pd.read_csv(DATA, low_memory=False)
    clip_emb = np.load(EMB / "emb_image.npy")
    has = np.abs(clip_emb).sum(1) > 0
    dino_emb = build_dino(df, has)

    rng = random.Random(SEED)
    picked = rng.sample(list(np.flatnonzero(has)), 600)          # same draw as photo_match_experiment.py
    val, test = picked[:300], picked[300:]
    rest = sorted(set(np.flatnonzero(has)) - set(picked))
    train = random.Random(SEED + 7).sample(rest, 3000)
    copy_rng = random.Random(SEED + 99)
    copies = {i: visitor_copy(Image.open(image_path(df.at[i, "id"])).convert("RGB"), copy_rng) for i in train + val + test}

    dino, clip_model = Dino(), SentenceTransformer(CLIP_MODEL, device=DEVICE)
    Xtr, ytr = make(train, copies, dino, clip_model, dino_emb, clip_emb, has, df)
    Xva, _ = make(val, copies, dino, clip_model, dino_emb, clip_emb, has, df)
    Xte, _ = make(test, copies, dino, clip_model, dino_emb, clip_emb, has, df)

    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=SEED)
    model.fit(Xtr, ytr)
    cut = max(np.arange(0.2, 0.9, 0.02), key=lambda c: balanced(model, Xva, c)[0])
    acc, found, rejected = balanced(model, Xte, cut)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "cut": float(cut)}, MODEL)
    lines = ["Trained photo verifier (gradient-boosted trees on DINOv2 + CLIP clues + DINOv2 patch matching)",
             f"train {len(train):,} artifacts ({len(ytr):,} examples), validation 300, TEST 300 (reported)",
             f"probability cut-off chosen on validation: {cut:.2f}",
             f"TEST accuracy {acc:.1%}  (found the right artifact {found:.1%}, correctly said 'not in collection' {rejected:.1%})"]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
