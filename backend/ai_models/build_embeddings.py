"""
Week 5 - Method C (deep learning): turn every artifact into "meaning" vectors.

Two pre-trained models (no training needed, they download once, ~700 MB in total):
    all-MiniLM-L6-v2  (Sentence-Transformers, a small BERT model)
        reads the TEXT and understands meaning: "war" is close to "sword" and "helmet".
    clip-ViT-B-32     (CLIP by OpenAI)
        looks at the PHOTO. It puts images and words in the same space, so the
        word "horse" lands close to photos of horses, even if the title only says "Jug".

What this script does (safe to stop and run again, it continues where it stopped):
    1. downloads each artifact's photo once (small copy, 256 px) into data/images/
    2. text vectors  -> data/processed/emb_text.npy   (20,000 x 384)
    3. image vectors -> data/processed/emb_image.npy  (20,000 x 512, zeros = no photo)

Time: photos 20-40 min (depends on internet), vectors a few minutes on the GPU
(longer on the processor).

Run:  python backend/ai_models/build_embeddings.py
"""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "artifacts.csv"
IMAGES = ROOT / "data" / "images"
EMB_TEXT = ROOT / "data" / "processed" / "emb_text.npy"
EMB_IMAGE = ROOT / "data" / "processed" / "emb_image.npy"
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CLIP_MODEL = "sentence-transformers/clip-ViT-B-32"
THUMB = 256


def has_photo(url) -> bool:
    return isinstance(url, str) and url.startswith("http")


def image_path(artifact_id: str) -> Path:
    return IMAGES / f"{artifact_id}.jpg"


def download_one(args):
    """Download one photo, shrink it to 256 px and save it. Returns True if the file exists afterwards."""
    artifact_id, url = args
    path = image_path(artifact_id)
    if path.exists():
        return True
    for _ in range(3):
        try:
            r = requests.get(url, timeout=30, headers={"User-Agent": "AIE491-student-museum-recommender"})
            if r.ok:
                img = Image.open(BytesIO(r.content)).convert("RGB")
                img.thumbnail((THUMB, THUMB))
                img.save(path, quality=88)
                return True
        except Exception:
            pass
    return False


def download_photos(df: pd.DataFrame) -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    jobs = [(a, u) for a, u in zip(df["id"], df["image_url"]) if has_photo(u) and not image_path(a).exists()]
    print(f"Step 1: {len(jobs):,} photos to download ({len(df) - len(jobs):,} already done or no photo).")
    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for ok in pool.map(download_one, jobs):
            done += 1
            if done % 500 == 0:
                print(f"  {done:,} / {len(jobs):,}")
    print("  photos ready.")


def pick_device() -> str:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using the {'graphics card (GPU)' if device == 'cuda' else 'processor (CPU) - slower but fine'}.")
    return device


def text_vectors(df: pd.DataFrame, device: str) -> None:
    from sentence_transformers import SentenceTransformer
    print("Step 2: text vectors (Sentence-Transformers)...")
    model = SentenceTransformer(TEXT_MODEL, device=device)
    vectors = model.encode(df["text"].fillna("").tolist(), batch_size=128,
                           normalize_embeddings=True, show_progress_bar=True)
    np.save(EMB_TEXT, vectors.astype(np.float32))
    print(f"  saved {vectors.shape} -> {EMB_TEXT.relative_to(ROOT)}")


def image_vectors(df: pd.DataFrame, device: str, batch: int = 64) -> None:
    from sentence_transformers import SentenceTransformer
    print("Step 3: image vectors (CLIP)...")
    model = SentenceTransformer(CLIP_MODEL, device=device)
    vectors = np.zeros((len(df), 512), dtype=np.float32)
    rows = [i for i, a in enumerate(df["id"]) if image_path(a).exists()]
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        images = []
        for i in chunk:
            with Image.open(image_path(df.at[i, "id"])) as img:
                images.append(img.convert("RGB"))
        vectors[chunk] = model.encode(images, batch_size=batch, normalize_embeddings=True)
        if (start // batch) % 20 == 0:
            print(f"  {min(start + batch, len(rows)):,} / {len(rows):,} photos")
    np.save(EMB_IMAGE, vectors)
    print(f"  saved {vectors.shape} -> {EMB_IMAGE.relative_to(ROOT)} ({len(rows):,} with a photo)")


def main() -> None:
    df = pd.read_csv(DATA)
    download_photos(df)
    device = pick_device()
    text_vectors(df, device)
    image_vectors(df, device)
    print("\nDone. Restart demo_web.py to use Method C and meaning search.")


if __name__ == "__main__":
    main()
