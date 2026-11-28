"""
Dataset v3 - dataset v2 + every Turkey/Cyprus artifact from three more museums.

    v2 (The Met + Cleveland, 20,000)  +  V&A, Art Institute of Chicago, Walters (collect_more_museums.py)

The professor asked for 15,000-20,000 artifacts, so the total stays at 20,000: for every new
Turkey/Cyprus artifact we drop one "other country" Cleveland artifact that has NO description
(random, seed 42). That keeps every Cyprus/Turkey object and raises the share with a description.

New columns (filled later, always kept apart from the museum's own data):
    ai_description      text written by the vision-language model (fill_descriptions.py)
    culture_ai, material_ai   labels predicted by the trained classifier (fill_labels.py)
    licence             "CC0 / public domain" or "V&A: non-commercial use"

Run:  python backend/data_pipeline/build_dataset_v3.py      (dataset v2 is kept as data/processed/artifacts_v2.csv)
"""
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "artifacts.csv"
V2 = ROOT / "data" / "processed" / "artifacts_v2.csv"
SEED = 42


def main():
    if not V2.exists():
        shutil.copy(OUT, V2)
        print(f"Dataset v2 kept as {V2.relative_to(ROOT)}")
    v2 = pd.read_csv(V2)
    extras = [pd.read_csv(f) for f in sorted(RAW.glob("extra_*.csv"))]
    new = pd.concat(extras, ignore_index=True)
    new = new[~new["id"].isin(v2["id"])][v2.columns]
    print("New artifacts by museum:", new["museum"].value_counts().to_dict())

    # Make room: drop the same number of 'other country' Cleveland artifacts WITHOUT a description.
    can_drop = v2[(v2["museum"] == "Cleveland") & v2["focus"].isna() & v2["description"].isna()]
    drop = can_drop.sample(n=min(len(new), len(can_drop)), random_state=SEED).index
    df = pd.concat([v2.drop(index=drop), new], ignore_index=True)
    df["licence"] = df["museum"].map(lambda m: "V&A: free for non-commercial use" if m == "V&A" else "CC0 / public domain")
    for col in ["ai_description", "culture_ai", "material_ai"]:
        df[col] = None
    df.to_csv(OUT, index=False)

    focus = df["focus"].fillna("Other")
    print(f"\nSaved {len(df):,} artifacts -> {OUT.relative_to(ROOT)} (dropped {len(drop):,} undescribed 'other' Cleveland objects)")
    print(df["museum"].value_counts().to_string())
    print("Focus:", focus.value_counts().to_dict())
    print(f"With a museum description: {df['description'].notna().mean():.1%} (v2: {v2['description'].notna().mean():.1%})")


if __name__ == "__main__":
    main()
