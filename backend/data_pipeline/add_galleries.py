"""
Week 4 - Add each artifact's gallery to artifacts.csv (for "suggest a gallery").

It only ADDS one column. It does not re-pick the 2,000 artifacts, so the frozen
dataset stays the same. Artifacts not on display get an empty gallery.

Run once:  python backend/data_pipeline/add_galleries.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "cma_objects.csv"
DATA = ROOT / "data" / "processed" / "artifacts.csv"


def main() -> None:
    df = pd.read_csv(DATA)
    if "gallery" in df.columns:
        print("artifacts.csv already has a gallery column. Nothing to do.")
        return
    raw = pd.read_csv(RAW, usecols=["id", "current_location"], low_memory=False)
    df = df.merge(raw.rename(columns={"current_location": "gallery"}), on="id", how="left")
    df.to_csv(DATA, index=False)
    on_display = df["gallery"].notna()
    print(f"{on_display.sum():,} of {len(df):,} artifacts are on display "
          f"({on_display.mean():.0%}) in {df['gallery'].nunique()} galleries.")


if __name__ == "__main__":
    main()
