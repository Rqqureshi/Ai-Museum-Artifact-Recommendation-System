"""
Week 2 - Build the clean dataset of 2,000 artifacts (Cleveland Museum of Art).

Why Cleveland and not The Met?  (see results/week1_field_completeness.csv)
    The Met's file has NO description field, so Method A (TF-IDF on text)
    would only have the short title to work with. Cleveland has a written
    description for ~37% of open records, plus an image link for ~98%.
    That is the deciding factor for our research question.

Pipeline (each step prints how many records are left):
    1. Keep open-licence (CC0) records only        -> we may show them
    2. Keep records with a description AND image   -> Method A + web app
    3. Keep 3-D objects (drop prints, paintings,
       photos, book pages...)                      -> "artifacts", not pictures
    4. Clean the text (remove HTML tags), then
       remove duplicate descriptions               -> objects that share one text
                                                      would be fake "perfect" matches
    5. Remove very short descriptions (<25 words)  -> too little for TF-IDF
    6. Normalise the 3 metadata fields for Method B:
         culture  -> one place name   ("Greece, Attica, 5th c." -> "Greece")
         material -> one main material ("tin-glazed earthenware" -> "Ceramic")
         period   -> a time band from the date ("-480" -> "1000 BCE – 1 CE")
    7. Pick 2,000 records, keeping each department's share (stratified sample)

Run:  python backend/data_pipeline/build_dataset.py
"""
import html
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "cma_objects.csv"
OUT = ROOT / "data" / "processed" / "artifacts.csv"
TARGET_SIZE = 2000
MIN_WORDS = 25
SEED = 42

# Object types that are flat pictures or book pages, not 3-D artifacts.
FLAT_TYPES = {
    "Bound Volume", "Painting", "Print", "Drawing", "Manuscript", "Photograph",
    "Portfolio", "Portrait Miniature", "Calligraphy", "Monotype", "Woodblock",
    "Book Binding", "Mixed Media",
}

# ---------------------------------------------------------------- culture
DIRECTION_WORDS = (
    "Northern", "Southern", "Eastern", "Western", "Central", "Northwestern",
    "Northeastern", "Southwestern", "Southeastern", "Southeast", "Southwest",
    "Northeast", "Northwest", "North", "South", "East", "West", "Upper", "Lower",
)
CULTURE_ALIASES = {
    "Greek": "Greece", "Roman": "Rome", "Italian": "Italy", "Mughal India": "India",
    "America": "United States", "Byzantium": "Byzantium", "Iran or Iraq": "Iran",
    "Myanmar (Burma)": "Myanmar", "[]": "Unknown", "": "Unknown",
}


def normalise_culture(raw: str) -> str:
    """'Greece, Attica, 5th century BCE' -> 'Greece'; 'Northern India' -> 'India'."""
    first = str(raw).split(",")[0].strip()
    if first in CULTURE_ALIASES:
        return CULTURE_ALIASES[first]
    # "Germany or Austria (Innsbruck)" -> "Germany"
    first = re.split(r"\s+or\s+|\s*\(", first)[0].strip()
    words = first.split(" ")
    if len(words) > 1 and words[0] in DIRECTION_WORDS:
        first = " ".join(words[1:])
    return CULTURE_ALIASES.get(first, first)


# ---------------------------------------------------------------- material
# Museums list the MAIN material first, so we take the keyword that
# appears EARLIEST in the text (not the first rule in this list).
MATERIAL_KEYWORDS = {
    "Ceramic": ["porcelain", "earthenware", "stoneware", "terracotta", "ceramic",
                "pottery", "faience", "clay", "maiolica", "celadon", "fritware", "kaolin",
                "ware"],
    "Glass": ["glass"],
    "Jade": ["jade", "nephrite", "jadeite"],
    "Stone": ["marble", "limestone", "sandstone", "granite", "basalt", "alabaster",
              "stone", "schist", "steatite", "diorite", "quartz", "chalcedony",
              "carnelian", "lapis", "serpentine", "obsidian", "rock crystal",
              "granodiorite", "graywacke", "greywacke", "travertine", "soapstone",
              "agate", "jasper", "porphyry", "stucco", "plaster"],
    "Ivory/Bone": ["ivory", "bone", "horn", "tusk"],
    "Textile": ["silk", "cotton", "wool", "linen", "lace", "weave", "velvet",
                "embroider", "tapestry", "satin", "damask", "twill", "tabby",
                "bast", "fiber", "felt", "thread"],
    "Bronze": ["bronze"],
    "Iron/Steel": ["iron", "steel"],
    "Silver": ["silver"],
    "Gold": ["gold"],
    "Copper/Brass": ["copper", "brass", "copper alloy", "pewter", "tin", "lead", "electrum"],
    "Wood/Lacquer": ["wood", "lacquer", "bamboo", "boxwood", "oak", "walnut", "mahogany",
                     "rosewood", "lindenwood", "linden", "cedar", "pine", "cherry", "maple",
                     "ebony", "teak", "poplar", "huanghuali"],
    "Enamel": ["enamel"],
    "Leather": ["leather", "hide", "skin"],
    "Paper": ["paper", "vellum", "parchment"],
    "Shell/Pearl": ["shell", "pearl", "coral", "mother-of-pearl"],
}
_MATERIAL_PATTERNS = [
    (material, re.compile(r"\b" + re.escape(word)))
    for material, words in MATERIAL_KEYWORDS.items()
    for word in words
]


# "tin-glazed earthenware" is a ceramic, not tin: remove glaze words first.
GLAZE_RE = re.compile(r"\b(tin|lead|salt|ash)[- ]glaz\w*")


def normalise_material(raw: str) -> str:
    """'tin-glazed earthenware (maiolica)' -> 'Ceramic'; 'gilt bronze' -> 'Bronze'."""
    text = GLAZE_RE.sub(" ", str(raw).lower())
    best, best_pos = "Other", len(text) + 1
    for material, pattern in _MATERIAL_PATTERNS:
        match = pattern.search(text)
        if match and match.start() < best_pos:
            best, best_pos = material, match.start()
    return best


# ---------------------------------------------------------------- period
PERIOD_BANDS = [  # (end year of band, label); negative = BCE
    (-1000, "Before 1000 BCE"),
    (0, "1000 BCE – 1 CE"),
    (500, "1 – 500 CE"),
    (1000, "500 – 1000"),
    (1400, "1000 – 1400"),
    (1600, "1400 – 1600"),
    (1800, "1600 – 1800"),
    (1900, "1800 – 1900"),
    (9999, "1900 and later"),
]


def period_band(year: float) -> str:
    for end, label in PERIOD_BANDS:
        if year < end:
            return label
    return PERIOD_BANDS[-1][1]


def century_label(year: float) -> str:
    """-480 -> '5th century BCE', 1650 -> '17th century'."""
    y = int(year)
    n = (abs(y) - 1) // 100 + 1 if y != 0 else 1
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix} century" + (" BCE" if y < 0 else "")


# ---------------------------------------------------------------- text
TAG_RE = re.compile(r"<[^>]+>")


def clean_text(raw: str) -> str:
    """Remove HTML tags like <em>, decode &amp; etc., squeeze spaces."""
    text = html.unescape(TAG_RE.sub(" ", str(raw)))
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- sampling
def stratified_sample(df: pd.DataFrame, by: str, n: int, seed: int) -> pd.DataFrame:
    """Pick n rows so each group keeps its share of the dataset (largest-remainder rounding)."""
    share = df[by].value_counts() / len(df) * n
    quota = share.astype(int)
    remainder = (share - quota).sort_values(ascending=False)
    quota[remainder.index[: n - quota.sum()]] += 1
    parts = [df[df[by] == group].sample(k, random_state=seed) for group, k in quota.items() if k > 0]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def main() -> None:
    df = pd.read_csv(RAW, low_memory=False)
    print(f"{'All Cleveland records':<45}{len(df):>7,}")

    def step(name: str, frame: pd.DataFrame) -> pd.DataFrame:
        print(f"{name:<45}{len(frame):>7,}")
        return frame

    df = step("1. Open licence (CC0)", df[df["share_license_status"] == "CC0"])
    df = step("2. Has description and image", df[df["description"].notna() & df["image_web"].notna()])
    df = step("3. 3-D objects only", df[~df["type"].isin(FLAT_TYPES)])
    # Clean first, so two texts that differ only in HTML tags count as duplicates.
    df = df.assign(description=df["description"].map(clean_text))
    df = step("4. Duplicate descriptions removed", df.drop_duplicates("description"))
    df = step(f"5. Description of {MIN_WORDS}+ words",
              df[df["description"].str.split().str.len() >= MIN_WORDS])
    df = step("   Has a date", df[df["creation_date_earliest"].notna() & df["creation_date_latest"].notna()])

    out = pd.DataFrame({
        "id": df["id"],
        "accession_number": df["accession_number"],
        "title": df["title"].map(clean_text),
        "description": df["description"],
        "culture": df["culture"].map(normalise_culture),
        "material": df["technique"].map(normalise_material),
        "period": ((df["creation_date_earliest"] + df["creation_date_latest"]) / 2).map(period_band),
        "century": ((df["creation_date_earliest"] + df["creation_date_latest"]) / 2).map(century_label),
        "type": df["type"],
        "department": df["department"],
        "date_label": df["creation_date"],
        "year_start": df["creation_date_earliest"].astype(int),
        "year_end": df["creation_date_latest"].astype(int),
        "culture_raw": df["culture"],
        "material_raw": df["technique"],
        "image_url": df["image_web"],
        "museum_url": df["url"],
    })
    # The text Method A will read. Metadata stays in its own columns for Method B.
    out["text"] = out["title"] + ". " + out["description"]

    out = stratified_sample(out, by="department", n=TARGET_SIZE, seed=SEED)
    step("7. Stratified sample by department", out)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"\nSaved {len(out):,} artifacts -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
