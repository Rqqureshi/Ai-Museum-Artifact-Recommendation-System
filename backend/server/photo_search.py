"""
Search by photo for the website: DINOv2 finds the most similar artifact photos, and the trained
verifier (photo_verifier.py) decides "this artifact is in our collection" or "not in our collection".
Held-out test accuracy of the decision: 90.8% (results/photo_verifier.txt).
"""
from pathlib import Path

import joblib
import numpy as np

from build_embeddings import CLIP_MODEL
from photo_match_experiment import Dino
from photo_verifier import clues, patch_clues, top2

VERIFIER = Path(__file__).resolve().parents[2] / "data" / "models" / "photo_verifier.joblib"


class PhotoSearch:
    def __init__(self, rec):
        self.rec = rec
        self.dino = Dino()
        v = joblib.load(VERIFIER)
        self.verifier, self.cut = v["model"], v["cut"]

    def vectors(self, image):
        """DINOv2 and CLIP vectors of one photo (also used when a visitor contributes an artifact)."""
        image = image.convert("RGB")
        d = self.dino.encode([image])[0]
        c = self.rec._model(CLIP_MODEL).encode([image], normalize_embeddings=True)[0]
        return d, c

    def search(self, image, k=8):
        image = image.convert("RGB")
        d_vec, c_vec = self.vectors(image)
        has = self.rec.has_image
        D, C = self.rec.emb_dino @ d_vec, self.rec.emb_image @ c_vec
        D[~has] = C[~has] = -1
        f, top = clues(D, C)
        f = np.r_[f, patch_clues(self.dino, self.rec.df, image, top2(D))]
        prob = float(self.verifier.predict_proba(f[None])[0, 1])
        found = prob >= self.cut
        order = [int(i) for i in np.argsort(-D)[:k + 1]]
        similar = [(i, float(D[i])) for i in order if not (found and i == top)][:k]
        return {"found": found, "best": int(top), "confidence": prob, "similar": similar}
