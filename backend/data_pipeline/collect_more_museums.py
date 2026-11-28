"""
Dataset v3, step 1 - collect MORE Turkey- and Cyprus-related artifacts from other museums.

Why: dataset v2 only had The Met and Cleveland. Rafay's tests showed too many gaps, so we add
every museum we found that publishes open data WITHOUT needing an account or key:

    Victoria and Albert Museum (London)   V&A Collections API v2      big Ottoman / Iznik collection
    Art Institute of Chicago              AIC public API              public-domain works only (CC0)
    Walters Art Museum (Baltimore)        open-data CSV on GitHub     CC0

Not used (and why, for the report):
    Smithsonian, Harvard, Rijksmuseum, Cooper Hewitt  -> need a personal API key
    Europeana                                         -> mostly manuscripts, photos and postcards, not 3-D objects
    Topkapi, Istanbul Archaeology Museums, Turkish Ministry of Culture -> no open data / API

Every museum is converted to the SAME columns as dataset v2 (same cleaning rules from
build_dataset.py), so Methods A, B and C treat all artifacts the same way.
Only 3-D objects with a photo and a date are kept (no prints, drawings, photographs, paintings, books).

Output: data/raw/extra_vam.csv, extra_aic.csv, extra_walters.csv
Run:    python backend/data_pipeline/collect_more_museums.py        (about 1 hour: the V&A needs one request per object)
"""
import io
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from build_dataset import clean_text, normalise_material
from build_dataset_v2 import CYPRUS, TURKEY, bands, focus_of

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
HEADERS = {"User-Agent": "AIE491-student-museum-recommender (academic project)"}
FLAT = re.compile(r"photograph|print|drawing|watercolou?r|painting|poster|postcard|negative|manuscript|book|"
                  r"album|map|page|folio|calligraph|miniature|lithograph|engraving|etching|sketch|design|"
                  r"transparency|slide|card|letter|document|ephemera|leaf", re.I)
# Places that mean "Turkey" or "Cyprus" in museum records (used to search the V&A by place).
VAM_PLACES = ["Turkey", "Istanbul", "Constantinople", "Iznik", "Bursa", "Anatolia", "Kütahya", "Kutahya", "Izmir",
              "Smyrna", "Uşak", "Usak", "Konya", "Ladik", "Bergama", "Ghiordes", "Gördes", "Kula", "Milas",
              "Çanakkale", "Canakkale", "Trabzon", "Ottoman Empire", "Cyprus", "Nicosia", "Famagusta", "Lefkara"]


def get(url, **kw):
    for attempt in range(4):
        try:
            r = requests.get(url, headers=HEADERS, timeout=60, **kw)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 + 3 * attempt)
    return None


def year(text):
    m = re.match(r"(-?\d{1,4})", str(text or ""))
    return int(m.group(1)) if m else None


def finish(df: pd.DataFrame, museum: str) -> pd.DataFrame:
    """Shared last steps: focus, period bands, text for Method A, filters."""
    df = df[df["image_url"].notna() & df["year_start"].notna() & df["year_end"].notna()].copy()
    df = df[~df["type"].fillna("").str.contains(FLAT)]
    df["year_start"], df["year_end"] = df["year_start"].astype(int), df["year_end"].astype(int)
    df["period"], df["century"] = bands(df["year_start"], df["year_end"])
    df["focus"] = focus_of(df.pop("place_text"))
    df = df[df["focus"] != ""]
    df["museum"] = museum
    df["title"] = df["title"].fillna(df["type"]).fillna("Untitled").map(clean_text)
    df["description"] = df["description"].map(lambda d: clean_text(d) if isinstance(d, str) and d.strip() else None)
    # Same text on two objects would give a fake "perfect match": keep the first one only.
    df = df[df["description"].isna() | ~df["description"].duplicated()]
    # Culture label: the country (this keeps the Method B labels consistent with v2: "Turkey" / "Cyprus").
    df["culture"] = df["focus"]
    df["material"] = df["material_raw"].map(normalise_material)
    df["text"] = (df["title"] + ". " + df["type"].fillna("") + ". " + df["description"].fillna("")) \
        .map(lambda t: re.sub(r"(\.\s*)+", ". ", t).strip(". ").strip())
    return df


# ====================================================================== V&A
# Turkish craft words (from the handicraft articles Rafay sent). A word search also finds objects whose
# place is missing but whose style or description says Ottoman/Turkish; finish() keeps only those.
VAM_WORDS = ["Ottoman", "Iznik", "Turkish", "kilim", "Turkish carpet", "Turkish embroidery", "oya", "ebru",
             "Karagoz", "meerschaum", "Kutahya", "Canakkale", "tombak", "Seljuk", "Cypriot"]


def vam_ids():
    ids = {}
    searches = [{"q_place_name": p} for p in VAM_PLACES] + [{"q": w} for w in VAM_WORDS]
    for search in searches:
        place = list(search.values())[0]
        page = 1
        while True:
            r = get("https://api.vam.ac.uk/v2/objects/search",
                    params={**search, "images_exist": 1, "page_size": 100, "page": page})
            if r is None:
                break
            data = r.json()
            for rec in data["records"]:
                if not FLAT.search(rec.get("objectType") or ""):
                    ids[rec["systemNumber"]] = rec.get("objectType")
            if page >= data["info"]["pages"]:
                break
            page += 1
        print(f"  V&A place '{place}': {len(ids):,} 3-D objects so far")
    return list(ids)


def vam_one(system_number):
    r = get(f"https://api.vam.ac.uk/v2/object/{system_number}")
    if r is None:
        return None
    o = r.json()
    rec, meta = o["record"], o.get("meta", {})
    dates = (rec.get("productionDates") or [{}])[0].get("date", {})
    places = " | ".join(p["place"]["text"] for p in rec.get("placesOfOrigin") or [])
    styles = " | ".join(s["text"] for s in rec.get("styles") or [])
    titles = rec.get("titles") or []
    loc = rec.get("_currentLocation") or {}  # only in search results; detail uses galleryLocations
    gal = [g.get("current", {}).get("text") for g in rec.get("galleryLocations") or [] if g.get("current")]
    iiif = (meta.get("images") or {}).get("_iiif_image")
    return {
        "id": "vam-" + system_number,
        "title": titles[0]["title"] if titles else None,
        "description": rec.get("summaryDescription") or rec.get("physicalDescription") or None,
        "type": rec.get("objectType"),
        "department": ((rec.get("categories") or [{}])[0]).get("text"),
        "date_label": dates.get("text", ""),
        "year_start": year(dates.get("earliest")), "year_end": year(dates.get("latest")),
        "culture_raw": places, "material_raw": rec.get("materialsAndTechniques") or "",
        "image_url": iiif + "full/!800,800/0/default.jpg" if iiif else None,
        "museum_url": f"https://collections.vam.ac.uk/item/{system_number}/",
        "gallery": f"V&A, {gal[0]}" if gal and gal[0] else None,
        "public_domain": False,           # V&A images: free for non-commercial and educational use
        "place_text": f"{places} | {styles} | {rec.get('briefDescription', '')}",
    }


def collect_vam():
    print("V&A: finding objects by place of origin...")
    ids = vam_ids()
    print(f"V&A: downloading details of {len(ids):,} objects (one request each)...")
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, row in enumerate(pool.map(vam_one, ids), start=1):
            if row:
                rows.append(row)
            if n % 250 == 0:
                print(f"  {n:,} / {len(ids):,}")
    return finish(pd.DataFrame(rows), "V&A")


# ====================================================================== Art Institute of Chicago
AIC_FIELDS = ["id", "title", "place_of_origin", "description", "short_description", "medium_display", "image_id",
              "date_display", "date_start", "date_end", "artwork_type_title", "department_title", "style_titles",
              "is_on_view", "gallery_title", "is_public_domain"]


def collect_aic():
    print("Art Institute of Chicago: searching...")
    should = [{"match_phrase": {"place_of_origin": p}} for p in
              ["Turkey", "Ottoman Empire", "Anatolia", "Istanbul", "Constantinople", "Iznik", "Cyprus", "Asia Minor"]]
    should += [{"match_phrase": {"style_titles": s}} for s in ["Ottoman", "Iznik", "Seljuk", "Cypriot"]]
    body = {"query": {"bool": {"should": should, "minimum_should_match": 1,
                               "filter": [{"term": {"is_public_domain": True}}]}},
            "fields": AIC_FIELDS, "limit": 100}
    rows, page = [], 1
    while True:
        r = requests.post("https://api.artic.edu/api/v1/artworks/search", json={**body, "page": page},
                          headers=HEADERS, timeout=60).json()
        for a in r["data"]:
            rows.append({
                "id": f"aic-{a['id']}", "title": a["title"], "description": a.get("description") or a.get("short_description"),
                "type": a.get("artwork_type_title"), "department": a.get("department_title"),
                "date_label": a.get("date_display") or "", "year_start": a.get("date_start"), "year_end": a.get("date_end"),
                "culture_raw": a.get("place_of_origin"), "material_raw": a.get("medium_display") or "",
                "image_url": f"https://www.artic.edu/iiif/2/{a['image_id']}/full/843,/0/default.jpg" if a.get("image_id") else None,
                "museum_url": f"https://www.artic.edu/artworks/{a['id']}",
                "gallery": f"Chicago, {a['gallery_title']}" if a.get("is_on_view") and a.get("gallery_title") else None,
                "public_domain": True,
                "place_text": f"{a.get('place_of_origin')} | {' | '.join(a.get('style_titles') or [])}",
            })
        if page >= r["pagination"]["total_pages"]:
            break
        page += 1
    print(f"  {len(rows):,} records")
    return finish(pd.DataFrame(rows), "Art Institute of Chicago")


# ====================================================================== Walters
WALTERS = "https://raw.githubusercontent.com/WaltersArtMuseum/api-thewalters-org/master/"


def collect_walters():
    print("Walters Art Museum: downloading open-data CSV...")
    art = pd.read_csv(io.StringIO(get(WALTERS + "art.csv").text), low_memory=False)
    media = pd.read_csv(io.StringIO(get(WALTERS + "media.csv").text), low_memory=False)
    media = media[media["IsPrimary"] == 1].drop_duplicates("ObjectID").set_index("ObjectID")["ImageURL"]
    place = art[["Culture", "Title", "Keywords", "Dynasty", "Style", "Period"]].fillna("").astype(str).agg(" | ".join, axis=1)
    art = art[place.str.lower().str.contains(f"{TURKEY}|{CYPRUS}", regex=True)]
    art = art[~art["Classification"].fillna("").str.contains("Manuscript|Painting|Drawing|Print|Photograph", case=False)]
    df = pd.DataFrame({
        "id": "wam-" + art["ObjectID"].astype(str), "title": art["Title"], "description": art["Description"],
        "type": art["ObjectName"], "department": art["Classification"], "date_label": art["DateText"].fillna(""),
        "year_start": art["DateBeginYear"], "year_end": art["DateEndYear"],
        "culture_raw": art["Culture"], "material_raw": art["Medium"].fillna(""),
        "image_url": art["ObjectID"].map(media), "museum_url": art["ResourceURL"],
        "gallery": art["MuseumLocation"].map(lambda g: f"Walters, {g}" if isinstance(g, str) and g.strip() else None),
        "public_domain": True,
        "place_text": place[art.index],
    })
    print(f"  {len(df):,} Turkey/Cyprus-related records")
    return finish(df, "Walters Art Museum")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, fn in [("aic", collect_aic), ("walters", collect_walters), ("vam", collect_vam)]:
        out = RAW / f"extra_{name}.csv"
        if out.exists():
            print(f"{out.name} already exists, skipping (delete it to collect again)")
            continue
        df = fn()
        df.to_csv(out, index=False)
        print(f"Saved {len(df):,} artifacts -> {out.relative_to(ROOT)}  "
              f"(Turkey {(df['focus'] == 'Turkey').sum():,}, Cyprus {(df['focus'] == 'Cyprus').sum():,}, "
              f"with description {df['description'].notna().mean():.0%})\n")


if __name__ == "__main__":
    main()
