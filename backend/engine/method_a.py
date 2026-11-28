"""
Week 3 - Method A: recommend similar artifacts using TEXT ONLY.

Idea in simple words:
    1. TF-IDF turns each artifact's text into a list of numbers.
       Each number says how IMPORTANT one word is for that artifact:
       - a word used a lot in THIS text   -> more important
       - a word used in almost ALL texts  -> less important ("the", "made")
    2. Cosine similarity compares two of these lists and gives a score
       from 0 (nothing in common) to 1 (the same text).
    3. For the chosen artifact, we sort all others by score and keep the top 5.

Run:
    python backend/engine/method_a.py              -> top 5 for 3 example artifacts
    python backend/engine/method_a.py heron        -> top 5 for the first artifact whose title contains "heron"
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "artifacts.csv"
RESULTS = ROOT / "results" / "method_a_examples.txt"
TOP_K = 5
META = ["culture", "material", "period"]  # NOT used for ranking here, only shown for comparison


def build_model(texts):
    """Step 1 + 2: turn every text into TF-IDF numbers, then compare every pair."""
    vectorizer = TfidfVectorizer(
        stop_words="english",  # ignore words like "the", "and", "of"
        sublinear_tf=True,     # a word used 10 times is not 10x more important than once
        min_df=2,              # ignore words that appear in only one artifact (often typos/names)
    )
    tfidf = vectorizer.fit_transform(texts)    # 2,000 rows x (number of words) columns
    similarity = cosine_similarity(tfidf)      # 2,000 x 2,000 table of scores
    return vectorizer, similarity


def recommend(similarity, index, k=TOP_K):
    """Step 3: the k artifacts with the highest score, never the artifact itself."""
    scores = similarity[index].copy()
    scores[index] = -1  # make sure an artifact is never recommended to itself
    best = scores.argsort()[::-1][:k]
    return [(int(i), float(scores[i])) for i in best]


def find(df, word):
    """Return the row number of the first artifact whose title contains the word."""
    hits = df.index[df["title"].str.contains(word, case=False, na=False)]
    return int(hits[0]) if len(hits) else None


def describe(df, query, recs):
    """Make a readable text block for one artifact and its recommendations."""
    q = df.loc[query]
    lines = [f"SELECTED: {q['title']}", f"          {q['culture']} | {q['material']} | {q['period']}", ""]
    for rank, (i, score) in enumerate(recs, start=1):
        r = df.loc[i]
        matches = sum(r[c] == q[c] for c in META)
        lines.append(f"  {rank}. {r['title'][:70]}")
        lines.append(f"     score {score:.3f} | {r['culture']} | {r['material']} | {r['period']} | {matches}/3 metadata match")
    return "\n".join(lines)


def main():
    df = pd.read_csv(DATA)
    vectorizer, similarity = build_model(df["text"])
    print(f"Artifacts: {len(df):,} | words in the TF-IDF vocabulary: {len(vectorizer.vocabulary_):,}\n")

    # Safety test from the plan: nothing should ever recommend itself.
    assert all(i not in [r for r, _ in recommend(similarity, i)] for i in range(len(df))), "self-recommendation!"
    print("Test passed: no artifact is recommended to itself.\n")

    words = sys.argv[1:] or ["vase", "bronze", "silk"]
    blocks = []
    for word in words:
        query = find(df, word)
        if query is None:
            print(f'No artifact title contains "{word}". Try another word.\n')
            continue
        block = describe(df, query, recommend(similarity, query))
        print(block, "\n")
        blocks.append(block)

    if not sys.argv[1:]:  # save the 3 default examples for the weekly report
        RESULTS.write_text("\n\n".join(blocks), encoding="utf-8")
        print(f"Saved to {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
