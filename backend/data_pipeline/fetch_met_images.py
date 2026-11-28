"""
Get photo links for The Met's artifacts (The Met's CSV file has no image links).

For each Met artifact that is public domain, it asks The Met's free API:
    https://collectionapi.metmuseum.org/public/collection/v1/objects/<id>
and saves "primaryImageSmall" into the image_url column of artifacts.csv.

- About 4,800 requests, roughly 10-15 minutes. Leave it running.
- Safe to stop (Ctrl + C) and run again: it saves every 200 artifacts and
  continues where it stopped.

Run:  python backend/data_pipeline/fetch_met_images.py
"""
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "artifacts.csv"
API = "https://collectionapi.metmuseum.org/public/collection/v1/objects/{}"
NO_IMAGE = "none"   # marks "asked already, no photo", so a re-run skips it
PAUSE = 0.06        # The Met allows 80 requests per second; we stay far below that
SAVE_EVERY = 200


def main() -> None:
    df = pd.read_csv(DATA)
    todo = df.index[(df["museum"] == "The Met") & df["public_domain"] & df["image_url"].isna()]
    print(f"{len(todo):,} Met artifacts still need a photo link.")
    session = requests.Session()
    session.headers["User-Agent"] = "AIE491-student-museum-recommender"
    found = 0
    try:
        for n, i in enumerate(todo, start=1):
            object_id = df.at[i, "id"].removeprefix("met-")
            for attempt in range(3):
                try:
                    r = session.get(API.format(object_id), timeout=20)
                except requests.RequestException:
                    time.sleep(2 * (attempt + 1))
                    continue
                if r.status_code in (403, 429, 500, 502, 503):   # busy: wait and try again
                    time.sleep(5 * (attempt + 1))
                    continue
                url = r.json().get("primaryImageSmall") if r.ok else ""
                df.at[i, "image_url"] = url or NO_IMAGE
                found += bool(url)
                break
            time.sleep(PAUSE)
            if n % SAVE_EVERY == 0:
                df.to_csv(DATA, index=False)
                print(f"  {n:,} / {len(todo):,} checked, {found:,} photos found (saved)")
    except KeyboardInterrupt:
        print("\nStopped. Progress is saved; run the script again to continue.")
    df.to_csv(DATA, index=False)
    have = df["image_url"].notna() & (df["image_url"] != NO_IMAGE)
    print(f"Done for now: {found:,} new photo links. "
          f"Artifacts with a photo: {have.sum():,} of {len(df):,} ({have.mean():.0%}).")


if __name__ == "__main__":
    main()
