"""
Dataset v2 - about 20,000 artifacts from all countries, including EVERY
Cyprus- and Turkey-related artifact we can find (professor's request, 19 Nov 2026).

Sources (both free, open data you already downloaded):
    The Met       -> every Cyprus/Turkey-related object (not prints or photos)
    Cleveland     -> every Cyprus/Turkey-related object, then other 3-D artifacts
                     from all countries until the total reaches 20,000

New columns compared with v1:
    museum   "The Met" or "Cleveland"
    focus    "Cyprus", "Turkey" or empty  -> for the app's "Cyprus & Turkey" filter
    gallery  where it is on display (if it is)

The text for Method A is: title + object type + description (if any) + tags.
Culture, material and period stay OUT of the text, so Method B is still a fair test.
The Met has no descriptions, so many texts are short. That is a finding, not a bug.

Run:  python backend/data_pipeline/build_dataset_v2.py
(The old 2,000-artifact file is kept as data/processed/artifacts_v1.csv.)
"""
import re
import shutil
from pathlib import Path

import pandas as pd

from build_dataset import (FLAT_TYPES, century_label, clean_text, normalise_culture,
                           normalise_material, period_band)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "artifacts.csv"
BACKUP = ROOT / "data" / "processed" / "artifacts_v1.csv"
TARGET = 20_000
SEED = 42

CYPRUS = r"cypr"
TURKEY = (r"turk(?!men)|anatolia|ottoman|iznik|seljuk|hittite|phrygia|lydia|urartu|ionia|caria|lycia|"
          r"ephesus|smyrna|bursa|cappadocia|asia minor|troad|pergamon|sardis|constantinople|istanbul")
MET_SKIP_DEPTS = {"Drawings and Prints", "Photographs", "The Libraries"}
EXTRA_ALIASES = {"Cypriot": "Cyprus", "Turkish": "Turkey", "Ottoman": "Turkey", "Byzantine": "Byzantium",
                 "Anatolian": "Anatolia", "nan": "Unknown"}


def culture_label(raw) -> str:
    """'Cypriot' -> 'Cyprus', 'probably Turkey' -> 'Turkey', 'Greek/Sardis' -> 'Greece'."""
    text = re.sub(r"^(probably|possibly|perhaps)\s+", "", str(raw).strip(), flags=re.I)
    first = normalise_culture(text.split("/")[0])
    return EXTRA_ALIASES.get(first, first)


def focus_of(text: pd.Series) -> pd.Series:
    """'Cyprus', 'Turkey' or '' from the place/culture words of each record."""
    text = text.fillna("").str.lower()
    out = pd.Series("", index=text.index)
    out[text.str.contains(TURKEY, regex=True)] = "Turkey"
    out[text.str.contains(CYPRUS, regex=True)] = "Cyprus"  # Cyprus wins if both appear
    return out


def bands(start: pd.Series, end: pd.Series):
    mid = (start + end) / 2
    return mid.map(period_band), mid.map(century_label)


def load_met() -> pd.DataFrame:
    m = pd.read_csv(RAW / "met_objects.csv", low_memory=False)
    place = m[["Culture", "Country", "Region", "Subregion", "City", "Locale", "Dynasty", "Period"]] \
        .fillna("").astype(str).agg(" | ".join, axis=1)
    m["focus"] = focus_of(place)
    m = m[(m["focus"] != "") & ~m["Department"].isin(MET_SKIP_DEPTS)]
    m = m[m["Object Begin Date"].notna() & m["Object End Date"].notna()]
    period, century = bands(m["Object Begin Date"], m["Object End Date"])
    title = m["Title"].fillna(m["Object Name"]).fillna("Untitled").map(clean_text)
    tags = m["Tags"].fillna("").str.replace("|", ", ", regex=False)
    gallery = m["Gallery Number"].map(lambda g: f"The Met, Gallery {g}" if pd.notna(g) else None)
    return pd.DataFrame({
        "id": "met-" + m["Object ID"].astype(str),
        "museum": "The Met",
        "title": title,
        "description": None,
        "text": (title + ". " + m["Object Name"].fillna("") + ". " + tags).str.strip(". "),
        "culture": m["Culture"].fillna(m["Country"]).map(culture_label),
        "material": m["Medium"].map(normalise_material),
        "period": period, "century": century,
        "type": m["Object Name"].fillna(m["Classification"]),
        "department": m["Department"],
        "date_label": m["Object Date"].fillna(""),
        "year_start": m["Object Begin Date"].astype(int), "year_end": m["Object End Date"].astype(int),
        "culture_raw": m["Culture"], "material_raw": m["Medium"],
        "image_url": None,  # filled later by fetch_met_images.py (The Met's CSV has no image links)
        "museum_url": m["Link Resource"],
        "gallery": gallery,
        "focus": m["focus"],
        "public_domain": m["Is Public Domain"].astype(bool),
    })


def load_cleveland() -> pd.DataFrame:
    c = pd.read_csv(RAW / "cma_objects.csv", low_memory=False)
    c = c[(c["share_license_status"] == "CC0") & c["image_web"].notna() & ~c["type"].isin(FLAT_TYPES)]
    c = c[c["creation_date_earliest"].notna() & c["creation_date_latest"].notna()]
    place = c[["culture", "find_spot", "title"]].fillna("").astype(str).agg(" | ".join, axis=1)
    c = c.assign(focus=focus_of(place))
    desc = c["description"].map(lambda d: clean_text(d) if pd.notna(d) else None)
    title = c["title"].map(clean_text)
    period, century = bands(c["creation_date_earliest"], c["creation_date_latest"])
    return pd.DataFrame({
        "id": "cma-" + c["id"].astype(str),
        "museum": "Cleveland",
        "title": title,
        "description": desc,
        "text": title + ". " + c["type"].fillna("") + ". " + desc.fillna(""),
        "culture": c["culture"].map(culture_label),
        "material": c["technique"].map(normalise_material),
        "period": period, "century": century,
        "type": c["type"], "department": c["department"],
        "date_label": c["creation_date"].fillna(""),
        "year_start": c["creation_date_earliest"].astype(int), "year_end": c["creation_date_latest"].astype(int),
        "culture_raw": c["culture"], "material_raw": c["technique"],
        "image_url": c["image_web"], "museum_url": c["url"],
        "gallery": c["current_location"].map(lambda g: f"Cleveland, {g}" if pd.notna(g) else None),
        "focus": c["focus"],
        "public_domain": True,
    })


def main() -> None:
    if OUT.exists() and not BACKUP.exists():
        shutil.copy(OUT, BACKUP)
        print(f"Old dataset kept as {BACKUP.relative_to(ROOT)}")

    met, cma = load_met(), load_cleveland()
    # Remove exact duplicate descriptions (only where a description exists).
    has_desc = cma["description"].notna()
    cma = pd.concat([cma[has_desc].drop_duplicates("description"), cma[~has_desc]])

    focus = pd.concat([met[met["focus"] != ""], cma[cma["focus"] != ""]])
    print(f"Cyprus/Turkey artifacts: The Met {(met['focus'] != '').sum():,} + "
          f"Cleveland {(cma['focus'] != '').sum():,} = {len(focus):,}")

    # Fill up to TARGET with other Cleveland artifacts: those WITH a description first.
    others = cma[cma["focus"] == ""].sample(frac=1, random_state=SEED)
    others = pd.concat([others[others["description"].notna()], others[others["description"].isna()]])
    df = pd.concat([focus, others.head(TARGET - len(focus))]).sample(frac=1, random_state=SEED)
    df = df.reset_index(drop=True)
    df["text"] = df["text"].map(lambda t: re.sub(r"(\.\s*)+", ". ", t).strip(". ").strip())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved {len(df):,} artifacts -> {OUT.relative_to(ROOT)}")
    print(df["museum"].value_counts().to_string())
    print("\nFocus:", df["focus"].replace("", "Other countries").value_counts().to_dict())
    print(f"With a description: {df['description'].notna().mean():.0%} | "
          f"with a photo link now: {df['image_url'].notna().mean():.0%} "
          f"(run fetch_met_images.py for The Met's photos)")
    print(f"Cultures: {df['culture'].nunique()} | materials: {df['material'].nunique()} | "
          f"words per text (median): {df['text'].str.split().str.len().median():.0f}")


if __name__ == "__main__":
    main()
