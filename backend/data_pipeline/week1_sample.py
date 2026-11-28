"""
Week 1 - Sample 100 records from each museum and measure field completeness.

The question: does each museum give us the five things the project needs?
    1. Text        - a written description, for the TF-IDF model (Method A)
    2. Culture     - metadata for Method B
    3. Material    - metadata for Method B
    4. Period/date - metadata for Method B
    5. Image       - for the web app

We only sample open-licence records (Met "Is Public Domain", CMA "CC0"),
because those are the ones we are allowed to show.

Run:  python backend/data_pipeline/week1_sample.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
SAMPLES = ROOT / "data" / "samples"
RESULTS = ROOT / "results"
SEED = 42  # fixed seed -> the same 100 records every time we run this

# Which column of each museum answers each of the five needs.
# None = the museum's file has no such column at all.
FIELD_MAP = {
    "Text (description)": {"met": None, "cma": "description"},
    "Culture": {"met": "Culture", "cma": "culture"},
    "Material": {"met": "Medium", "cma": "technique"},
    "Period": {"met": "Period", "cma": None},
    "Date (year range)": {"met": "Object Begin Date", "cma": "creation_date_earliest"},
    "Image link": {"met": None, "cma": "image_web"},
}


def is_filled(series: pd.Series) -> pd.Series:
    """A value counts as filled if it is not missing and not just spaces."""
    return series.notna() & series.astype(str).str.strip().ne("")


def completeness(df: pd.DataFrame, museum: str) -> dict:
    row = {}
    for need, cols in FIELD_MAP.items():
        col = cols[museum]
        row[need] = 0.0 if col is None else round(100 * is_filled(df[col]).mean(), 1)
    return row


def main() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    met = pd.read_csv(RAW / "met_objects.csv", low_memory=False)
    cma = pd.read_csv(RAW / "cma_objects.csv", low_memory=False)

    met_open = met[met["Is Public Domain"] == True]  # noqa: E712 (column holds True/False)
    cma_open = cma[cma["share_license_status"] == "CC0"]

    met_sample = met_open.sample(100, random_state=SEED)
    cma_sample = cma_open.sample(100, random_state=SEED)
    met_sample.to_csv(SAMPLES / "met_sample_100.csv", index=False)
    cma_sample.to_csv(SAMPLES / "cma_sample_100.csv", index=False)

    table = pd.DataFrame(
        {
            "The Met (100 sample)": completeness(met_sample, "met"),
            "Cleveland (100 sample)": completeness(cma_sample, "cma"),
            "The Met (all open records)": completeness(met_open, "met"),
            "Cleveland (all open records)": completeness(cma_open, "cma"),
        }
    )
    table.index.name = "Field (% of records filled)"
    table.to_csv(RESULTS / "week1_field_completeness.csv")

    print(f"Open-licence records: The Met {len(met_open):,} | Cleveland {len(cma_open):,}\n")
    print(table.to_string())
    print("\nNote: 0.0 means the museum's bulk file has no such column at all.")
    print("The Met gives image links only through its API (one call per object).")


if __name__ == "__main__":
    main()
