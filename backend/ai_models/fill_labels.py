"""
Dataset v3, gap filling (1) - TRAIN a classifier that predicts missing culture and material labels.

Idea: we already know the labels of ~95% of artifacts. Each artifact is described by its Method C
vectors (384 text-meaning numbers + 512 photo numbers). We train a classifier on the artifacts whose
label is known and use it for the ones where the museum gave none ("Unknown" culture, "Other" material).

    model     multinomial logistic regression (one weight per vector number per class)
    features  MiniLM text + CLIP photo + DINOv2 photo vectors (1,664 numbers)
    test      20% of the labelled artifacts are hidden during training (stratified, seed 42)
    safety    a label is filled ONLY if the model is at least 70% sure; otherwise it stays empty

The predictions go into NEW columns (culture_ai, material_ai + confidence). The museum's own
columns are never overwritten, so the report can always tell real data from AI-filled data.

Output: updates data/processed/artifacts.csv, writes results/label_model.txt
Run:    python backend/ai_models/fill_labels.py        (after build_embeddings.py)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "artifacts.csv"
EMB = ROOT / "data" / "processed"
REPORT = ROOT / "results" / "label_model.txt"
MISSING = {"culture": {"Unknown", "", "nan"}, "material": {"Other", "", "nan"}}
MIN_PER_CLASS = 30       # a culture needs 30+ examples to be learnable
CONFIDENCE = 0.70
SEED = 42


def main():
    df = pd.read_csv(DATA, low_memory=False)
    X = np.hstack([np.load(EMB / "emb_text.npy"), np.load(EMB / "emb_image.npy"), np.load(EMB / "emb_dino.npy")])
    assert len(X) == len(df), "Run build_embeddings.py on this dataset first."
    lines = [f"Label classifier (logistic regression on MiniLM + CLIP + DINOv2 vectors), {len(df):,} artifacts", ""]
    for field in ["culture", "material"]:
        y = df[field].fillna("").astype(str)
        missing = y.isin(MISSING[field]).to_numpy()
        counts = y[~missing].value_counts()
        classes = counts[counts >= MIN_PER_CLASS].index
        known = ~missing & y.isin(classes).to_numpy()

        Xtr, Xte, ytr, yte = train_test_split(X[known], y[known], test_size=0.2, stratify=y[known], random_state=SEED)
        model = LogisticRegression(max_iter=3000, C=4.0)   # C and features chosen on a validation split
        model.fit(Xtr, ytr)
        proba = model.predict_proba(Xte)
        pred = model.classes_[proba.argmax(1)]
        sure = proba.max(1) >= CONFIDENCE
        lines += [f"{field.upper()}: {len(classes)} classes, {known.sum():,} labelled artifacts, {missing.sum():,} missing",
                  f"  held-out accuracy (all)            {accuracy_score(yte, pred):.1%}",
                  f"  held-out macro F1                  {f1_score(yte, pred, average='macro'):.3f}",
                  f"  accuracy when >= {CONFIDENCE:.0%} sure        {accuracy_score(yte[sure], pred[sure]):.1%} "
                  f"(the model is that sure on {sure.mean():.0%} of test artifacts)",
                  f"  majority-class baseline            {(yte == ytr.value_counts().index[0]).mean():.1%}"]

        model.fit(X[known], y[known])                     # final model: all labelled artifacts
        if missing.any():
            p = model.predict_proba(X[missing])
            label, conf = model.classes_[p.argmax(1)], p.max(1)
            df[f"{field}_ai"] = df[f"{field}_ai"].astype(object)   # empty column is read as numbers
            df.loc[missing, f"{field}_ai"] = np.where(conf >= CONFIDENCE, label, None)
            df.loc[missing, f"{field}_ai_confidence"] = conf.round(3)
            lines.append(f"  filled {int((conf >= CONFIDENCE).sum()):,} of {missing.sum():,} missing labels (rest left empty)")
        lines.append("")
    df.to_csv(DATA, index=False)
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
