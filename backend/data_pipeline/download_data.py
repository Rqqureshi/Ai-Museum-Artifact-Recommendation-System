"""
Step 0 - Download the open-access data of both museums.

Both museums publish their whole collection as one CSV file on GitHub.
Downloading the file is faster and more reliable than calling the API
hundreds of times, and the file never changes while we work, so our
results can be reproduced.

    The Met:        github.com/metmuseum/openaccess          (~340 MB)
    Cleveland (CMA): github.com/ClevelandMuseumArt/openaccess (~130 MB)

Run:  python backend/data_pipeline/download_data.py
"""
from pathlib import Path

import requests

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

# The files are stored with Git LFS, so we use the "media" address,
# which returns the real file instead of a small pointer text.
FILES = {
    "met_objects.csv": "https://media.githubusercontent.com/media/metmuseum/openaccess/master/MetObjects.csv",
    "cma_objects.csv": "https://media.githubusercontent.com/media/ClevelandMuseumArt/openaccess/master/data.csv",
}


def download(url: str, target: Path) -> None:
    """Stream the file to disk in chunks so a 340 MB file doesn't fill the RAM."""
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        done = 0
        with open(target, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {target.name}: {done / total:6.1%}", end="")
    print(f"\r  {target.name}: done ({done / 1e6:.0f} MB)")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        target = RAW_DIR / name
        if target.exists():
            print(f"  {name}: already downloaded, skipping")
            continue
        download(url, target)


if __name__ == "__main__":
    main()
