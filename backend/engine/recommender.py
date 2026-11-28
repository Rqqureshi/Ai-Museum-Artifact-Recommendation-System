"""
Week 4 - The recommendation engine: search, Method A, Method B, visitor profiles.

Everything the app needs lives in ONE class, Recommender. The website (Week 5)
will just call its functions.

    search("greek vase")        -> artifacts matching the words
    similar(i, method="A")      -> top 5 like artifact i, TEXT ONLY
    similar(i, method="B")      -> top 5 like artifact i, TEXT + METADATA BONUS
    similar(i, method="C")      -> top 5 like artifact i, DEEP LEARNING (text meaning + photo)
    similar(i, method="D")      -> Method B on text + AI-generated descriptions (dataset v3 gap filling)
    search_meaning("war")       -> search by meaning, not exact words (Method C models)
    find_by_image(photo)        -> upload a photo: is this artifact in the database? + similar ones
    for_visitor(history, ...)   -> top 5 for a visitor, from what they viewed/liked
    explain(a, b)               -> WHY b was recommended for a
    galleries_for_visitor(...)  -> galleries with the most artifacts for this visitor

Method B in one line:
    score = text similarity + WEIGHT x (number of matching culture/material/period) / 3

The visitor profile in one line:
    profile = weighted AVERAGE of the TF-IDF rows of artifacts the visitor
              viewed (weight 1) or liked (weight 3); recent actions count more.

Run the demo:  python backend/engine/recommender.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "artifacts.csv"
EMB_TEXT = ROOT / "data" / "processed" / "emb_text.npy"
EMB_IMAGE = ROOT / "data" / "processed" / "emb_image.npy"
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CLIP_MODEL = "sentence-transformers/clip-ViT-B-32"
META = ["culture", "material", "period"]
ACTION_WEIGHT = {"view": 1.0, "like": 3.0}
HALF_LIFE_DAYS = 14  # an action from 14 days ago counts half as much as one from today
# Photo upload: say "this artifact is in the database" only if BOTH are true
# (both numbers chosen by calibrate_upload.py on 300 visitor-like photos: accuracy 68.0% on dataset v3,
#  versus 62.2% with the threshold alone):
MATCH_THRESHOLD = 0.85  # 1) the best photo similarity is at least this high, and
MATCH_GAP = 0.02        # 2) the best match beats the 2nd best by at least this much (a clear winner)


class Recommender:
    def __init__(self, df: pd.DataFrame, metadata_weight: float = 0.15):
        self.df = df.reset_index(drop=True)
        self.weight = metadata_weight
        self._build_text()
        # Method C: deep-learning vectors made by build_embeddings.py (if they exist yet)
        self.has_deep = EMB_TEXT.exists() and EMB_IMAGE.exists()
        if self.has_deep:
            self.emb_text = np.load(EMB_TEXT)     # meaning of the text, one row per artifact
            self.emb_image = np.load(EMB_IMAGE)   # what the photo looks like (all zeros = no photo)
            self.has_image = np.abs(self.emb_image).sum(axis=1) > 0
            dino = EMB_TEXT.with_name("emb_dino.npy")   # DINOv2 photo vectors (photo_match_experiment.py)
            self.emb_dino = np.load(dino) if dino.exists() else None
        self._models = {}

    def add_artifact(self, row: dict, text_vec, clip_vec, dino_vec) -> int:
        """Add a new (contributed) artifact to the live system; returns its index."""
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
        self.emb_text = np.vstack([self.emb_text, text_vec[None]])
        self.emb_image = np.vstack([self.emb_image, clip_vec[None]])
        self.has_image = np.append(self.has_image, True)
        if self.emb_dino is not None:
            self.emb_dino = np.vstack([self.emb_dino, dino_vec[None]])
        self._build_text()
        return len(self.df) - 1

    def _build_text(self):
        """TF-IDF (Methods A, B, D) and the label codes (Method B); rebuilt when an artifact is added."""
        # strip_accents: "Atatürk" and "ataturk" count as the same word
        self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2,
                                          strip_accents="unicode")
        self.tfidf = self.vectorizer.fit_transform(self.df["text"])   # 2,000 x vocabulary
        self.words = self.vectorizer.get_feature_names_out()
        # Method D (dataset v3): like Method B, but the text also includes the AI-generated
        # description (fill_descriptions.py) when the museum gave none. Answers the question
        # "does filling the gaps with deep learning help the text methods?"
        self.has_ai_text = "ai_description" in self.df.columns and self.df["ai_description"].notna().any()
        if self.has_ai_text:
            text_ai = self.df["text"] + ". " + self.df["ai_description"].fillna("")
            self.vectorizer_ai = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2,
                                                 strip_accents="unicode")
            self.tfidf_ai = self.vectorizer_ai.fit_transform(text_ai)
        # one row of 0/1 per field: same[f][i, j] = 1 if artifacts i and j share field f
        # Dataset v3: where the museum gave no culture/material, use the label predicted by
        # fill_labels.py (column <field>_ai). The museum's own column is never changed.
        self.meta_codes = {f: self.label(f).astype("category").cat.codes.to_numpy() for f in META}

    def label(self, field: str) -> pd.Series:
        """Museum label, or the AI-predicted one when the museum gave none."""
        own = self.df[field]
        ai = f"{field}_ai"
        if ai not in self.df.columns:
            return own
        missing = own.isna() | own.isin(["Unknown", "Other"])
        return own.where(~(missing & self.df[ai].notna()), self.df[ai])

    def _model(self, name):
        """Load a deep-learning model only when it is first needed (it takes a few seconds)."""
        if name not in self._models:
            from sentence_transformers import SentenceTransformer
            self._models[name] = SentenceTransformer(name)
        return self._models[name]

    # ------------------------------------------------------------ search
    def search(self, query: str, k: int = 10):
        """Turn the search words into TF-IDF numbers and compare them to every artifact."""
        q = self.vectorizer.transform([query])
        scores = cosine_similarity(q, self.tfidf).ravel()
        best = scores.argsort()[::-1][:k]
        return [(int(i), float(scores[i])) for i in best if scores[i] > 0]

    def search_meaning(self, query: str, k: int = 10):
        """Method C search: compare the MEANING of the words with the text and the photos.
        Each part is scaled to 0-1 (divided by its best score) and the two are added."""
        if not self.has_deep:
            return self.search(query, k)
        q_text = self._model(TEXT_MODEL).encode([query], normalize_embeddings=True)[0]
        q_clip = self._model(CLIP_MODEL).encode([query], normalize_embeddings=True)[0]
        text = self.emb_text @ q_text
        image = self.emb_image @ q_clip
        scores = text / max(text.max(), 1e-9) + image / max(image.max(), 1e-9)
        best = scores.argsort()[::-1][:k]
        return [(int(i), float(scores[i] / 2)) for i in best]

    def find_by_image(self, image, k: int = 5, match_threshold: float = MATCH_THRESHOLD):
        """Upload search: CLIP turns the uploaded photo into a vector and compares it with every
        artifact photo. If the best score is very high (>= threshold) we say "this artifact is in
        the database"; otherwise "not in the database, but here are similar artifacts"."""
        vec = self._model(CLIP_MODEL).encode([image.convert("RGB")], normalize_embeddings=True)[0]
        scores = self.emb_image @ vec
        best = scores.argsort()[::-1][:k + 1]
        top = int(best[0])
        clear_winner = scores[top] - scores[best[1]] >= MATCH_GAP
        found = bool(scores[top] >= match_threshold and clear_winner)
        others = [int(i) for i in best if not (found and i == top)][:k]
        return {"found": found, "best": top, "best_score": float(scores[top]),
                "similar": [(i, float(scores[i])) for i in others]}

    def _deep_scores(self, text_vec, image_vec) -> np.ndarray:
        """Method C score = half text meaning + half photo similarity (no photo = 0 for the photo half)."""
        return 0.5 * (self.emb_text @ text_vec) + 0.5 * (self.emb_image @ image_vec)

    # ------------------------------------------------------------ scores
    def _text_scores(self, vector) -> np.ndarray:
        return cosine_similarity(vector, self.tfidf).ravel()

    def _metadata_bonus(self, field_shares: dict) -> np.ndarray:
        """field_shares[f][code] = how much the query 'is' that value (1.0 for one artifact)."""
        bonus = np.zeros(len(self.df))
        for f, shares in field_shares.items():
            codes = self.meta_codes[f]
            bonus += np.array([shares.get(c, 0.0) for c in codes])
        return bonus / len(META)  # between 0 and 1

    def _top(self, scores: np.ndarray, exclude, k: int):
        scores = scores.copy()
        scores[list(exclude)] = -np.inf
        best = scores.argsort()[::-1][:k]
        return [(int(i), float(scores[i])) for i in best]

    # ------------------------------------------------------------ Method A / B for one artifact
    def similar(self, index: int, method: str = "B", k: int = 5):
        if method == "C" and self.has_deep:
            scores = self._deep_scores(self.emb_text[index], self.emb_image[index])
            return self._top(scores, exclude={index}, k=k)
        if method == "D" and self.has_ai_text:
            scores = cosine_similarity(self.tfidf_ai[index], self.tfidf_ai).ravel()
        else:
            scores = self._text_scores(self.tfidf[index])
        if method in ("B", "D"):
            shares = {f: {self.meta_codes[f][index]: 1.0} for f in META}
            scores = scores + self.weight * self._metadata_bonus(shares)
        return self._top(scores, exclude={index}, k=k)

    # ------------------------------------------------------------ visitor profile
    def _profile(self, history):
        """history = list of (artifact_index, action, days_ago). Returns profile vector + metadata shares."""
        weights, rows = [], []
        for index, action, days_ago in history:
            w = ACTION_WEIGHT[action] * 0.5 ** (days_ago / HALF_LIFE_DAYS)
            weights.append(w)
            rows.append(index)
        weights = np.array(weights) / sum(weights)
        vector = self.tfidf[rows].T.dot(weights).reshape(1, -1)   # weighted average of TF-IDF rows
        shares = {f: {} for f in META}
        for f in META:
            for index, w in zip(rows, weights):
                code = self.meta_codes[f][index]
                shares[f][code] = shares[f].get(code, 0.0) + w
        return np.asarray(vector), shares

    def for_visitor(self, history, method: str = "B", k: int = 5):
        """Recommend for a visitor; never show what they have already seen."""
        seen = {index for index, _, _ in history}
        if method == "C" and self.has_deep:
            rows = [i for i, _, _ in history]
            w = np.array([ACTION_WEIGHT[a] * 0.5 ** (d / HALF_LIFE_DAYS) for _, a, d in history])
            w = w / w.sum()
            text_vec, image_vec = w @ self.emb_text[rows], w @ self.emb_image[rows]
            return self._top(self._deep_scores(text_vec, image_vec), exclude=seen, k=k)
        vector, shares = self._profile(history)
        scores = self._text_scores(vector)
        if method == "B":
            scores = scores + self.weight * self._metadata_bonus(shares)
        return self._top(scores, exclude=seen, k=k)

    def galleries_for_visitor(self, history, k: int = 3, pool: int = 50):
        """Count where the visitor's best 50 matches are on display; return the top galleries."""
        if "gallery" not in self.df.columns:
            return []
        recs = self.for_visitor(history, method="B", k=pool)
        galleries = self.df.loc[[i for i, _ in recs], "gallery"].dropna()
        return list(galleries.value_counts().head(k).items())

    # ------------------------------------------------------------ explanation
    def explain(self, a: int, b: int, n_words: int = 3) -> str:
        """Why is b similar to a? Shared metadata + the words that add most to the score."""
        same = [f"same {f}: {self.df.at[a, f]}" for f in META if self.df.at[a, f] == self.df.at[b, f]]
        overlap = self.tfidf[a].multiply(self.tfidf[b]).toarray().ravel()
        top = [self.words[i] for i in overlap.argsort()[::-1][:n_words] if overlap[i] > 0]
        parts = same + ([f"shared words: {', '.join(top)}"] if top else [])
        if self.has_deep:
            parts.append(f"text meaning {float(self.emb_text[a] @ self.emb_text[b]):.2f}")
            if self.has_image[a] and self.has_image[b]:
                parts.append(f"photo similarity {float(self.emb_image[a] @ self.emb_image[b]):.2f}")
        return " · ".join(parts) if parts else "no shared details"


# ---------------------------------------------------------------- demo
def show(rec, items, reason_for=None):
    for rank, (i, score) in enumerate(items, start=1):
        r = rec.df.loc[i]
        print(f"  {rank}. {r['title'][:60]}  ({r['culture']}, {r['material']})  score {score:.3f}")
        if reason_for is not None:
            print(f"       why: {rec.explain(reason_for, i)}")


def main():
    rec = Recommender(pd.read_csv(DATA))

    print('1) SEARCH "horse"')
    show(rec, rec.search("horse", k=5))

    first = rec.search("horse", k=1)[0][0]
    print(f"\n2) SIMILAR TO: {rec.df.at[first, 'title']}")
    print("   Method A (text only):")
    show(rec, rec.similar(first, "A"))
    print("   Method B (text + metadata):")
    show(rec, rec.similar(first, "B"), reason_for=first)

    # A pretend visitor who liked two Greek artifacts and viewed a Roman one.
    def pick(word):
        return rec.search(word, k=1)[0][0]
    history = [(pick("amphora"), "like", 1), (pick("athena"), "like", 3), (pick("roman"), "view", 10)]
    print("\n3) VISITOR HISTORY")
    for i, action, days in history:
        print(f"   {action:<4} {days:>2} days ago: {rec.df.at[i, 'title'][:60]}")
    print("   Recommended for this visitor (Method B):")
    show(rec, rec.for_visitor(history, "B"))
    print("   Galleries to visit:")
    for gallery, count in rec.galleries_for_visitor(history):
        print(f"     {gallery}: {count} matching artifacts")


if __name__ == "__main__":
    main()
