"""
AI verification of a visitor's contribution (a new artifact with photo, details and an official source).

Every check returns pass / warn / fail with a plain-English reason, shown to the visitor.
The artifact is added only if no check FAILS.

    1. Required details      title, material or type, date and an official source link are present
    2. Official source       the link is https and on an official museum / government / university site
    3. Source matches        the source page opens and mentions the artifact's title (it is really about it)
    4. Is it an artifact?    CLIP zero-shot: is the photo a museum object, not a selfie, screenshot, landscape...
    5. Not a duplicate       the trained photo verifier (90.8% accurate) says it is NOT already in the collection
    6. Details fit the photo CLIP zero-shot: does the stated material look like what is in the photo? (warning only)
"""
import html
import ipaddress
import re
import socket
from urllib.parse import urlparse

import numpy as np
import requests

from build_dataset import MATERIAL_KEYWORDS, normalise_material
from build_embeddings import CLIP_MODEL

# Official sources: museum, government, university and cultural-heritage domains.
OFFICIAL_DOMAINS = [
    "metmuseum.org", "clevelandart.org", "vam.ac.uk", "artic.edu", "thewalters.org", "britishmuseum.org",
    "louvre.fr", "smithsonian.edu", "si.edu", "harvardartmuseums.org", "rijksmuseum.nl", "europeana.eu",
    "khm.at", "smb.museum", "museodelprado.es", "uffizi.it", "hermitagemuseum.org", "ashmolean.org",
    "fitzmuseum.cam.ac.uk", "getty.edu", "lacma.org", "mfa.org", "philamuseum.org", "brooklynmuseum.org",
    "muze.gov.tr", "ktb.gov.tr", "kultur.gov.tr", "muze.istanbul", "topkapisarayi.gov.tr", "turkiye.gov.tr",
    "cyprusmuseum.org.cy", "mcw.gov.cy", "wikidata.org", "commons.wikimedia.org",
]
OFFICIAL_SUFFIXES = [".museum", ".gov", ".gov.tr", ".gov.cy", ".gov.uk", ".edu", ".edu.tr", ".ac.uk", ".edu.cy"]
ARTIFACT_PROMPTS = ["a photo of a museum artifact", "a photo of an antique object", "a photo of a historical object in a museum",
                    "a photo of a sculpture", "a photo of pottery", "a photo of jewelry", "a photo of a textile or carpet",
                    "a photo of a coin", "a photo of a weapon or armour", "a photo of a tile"]
OTHER_PROMPTS = ["a selfie of a person", "a screenshot of text", "a photo of a landscape", "a cartoon or meme",
                 "a photo of food", "a photo of a car", "a photo of a pet", "a blank or blurry image",
                 "a scanned document", "explicit or offensive content"]


def check(name, status, reason):
    return {"check": name, "status": status, "reason": reason}


def is_official(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in OFFICIAL_DOMAINS) or any(host.endswith(s) for s in OFFICIAL_SUFFIXES)


def public_host(url: str) -> bool:
    """Never let a contribution make the server fetch a private / local address."""
    try:
        for info in socket.getaddrinfo(urlparse(url).hostname, 443):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False
        return True
    except (socket.gaierror, ValueError, TypeError):
        return False


def fetch_text(url: str) -> str:
    r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0 (museum-recommender verification)"},
                     allow_redirects=True, stream=True)
    r.raise_for_status()
    if not is_official(r.url):
        raise ValueError("redirected to a non-official site")
    body = r.raw.read(2_000_000, decode_content=True).decode(r.encoding or "utf-8", "replace")
    body = re.sub(r"<script.*?</script>|<style.*?</style>", " ", body, flags=re.S | re.I)
    return html.unescape(re.sub(r"<[^>]+>", " ", body)).lower()


def title_words(title: str):
    return [w for w in re.findall(r"[a-zA-ZÀ-žğüşöçıİĞÜŞÖÇ]{4,}", title.lower())]


def verify(data: dict, image, rec, photo_search) -> dict:
    results = []
    # 1 required details
    missing = [k for k in ["title", "source_url", "date_label"] if not str(data.get(k, "")).strip()]
    if not (data.get("material") or data.get("type")):
        missing.append("material or type")
    results.append(check("Required details", "fail" if missing else "pass",
                         f"Missing: {', '.join(missing)}." if missing else "Title, date, material/type and source are filled in."))
    url = str(data.get("source_url", "")).strip()

    # 2 official source
    ok_url = url.startswith("https://") and is_official(url)
    results.append(check("Official source", "pass" if ok_url else "fail",
                         f"{urlparse(url).hostname} is an official museum / government / university site."
                         if ok_url else "The source must be an https link to an official museum, government or university page."))

    # 3 source mentions the artifact
    if ok_url and public_host(url):
        try:
            page = fetch_text(url)
            words = title_words(data.get("title", ""))
            hits = [w for w in words if w in page]
            share = len(hits) / max(1, len(words))
            status = "pass" if words and share >= 0.5 else "fail"
            results.append(check("Source matches", status,
                                 f"The source page mentions {len(hits)} of {len(words)} title words."
                                 if words else "The title is too short to check against the source."))
        except Exception as e:  # noqa: BLE001 - any network problem means we could not verify
            results.append(check("Source matches", "fail", f"The source page could not be opened ({type(e).__name__})."))
    else:
        results.append(check("Source matches", "fail", "Skipped: the source link is not an official public page."))

    # 4 is it a photo of an artifact?
    clip = rec._model(CLIP_MODEL)
    img_vec = clip.encode([image.convert("RGB")], normalize_embeddings=True)[0]
    prompts = clip.encode(ARTIFACT_PROMPTS + OTHER_PROMPTS, normalize_embeddings=True)
    p = np.exp(100 * prompts @ img_vec); p /= p.sum()
    p_art = float(p[:len(ARTIFACT_PROMPTS)].sum())
    results.append(check("Photo shows an artifact", "pass" if p_art >= 0.6 else "fail",
                         f"CLIP is {p_art:.0%} sure the photo shows a museum object."))

    # 5 duplicate?
    found = photo_search.search(image, k=1)
    if found["found"]:
        b = found["best"]
        results.append(check("Not already in the collection", "fail",
                             f"This looks like \"{rec.df.at[b, 'title']}\" ({rec.df.at[b, 'museum']}), which is already here.",
                             ) | {"existing": b})
    else:
        results.append(check("Not already in the collection", "pass", "No matching artifact found in the collection."))

    # 6 does the stated material fit the photo? (warning only)
    stated = normalise_material(data.get("material", "")) if data.get("material") else None
    if stated and stated != "Other":
        names = list(MATERIAL_KEYWORDS)
        mp = clip.encode([f"a photo of an object made of {m.lower()}" for m in names], normalize_embeddings=True)
        q = np.exp(100 * mp @ img_vec); q /= q.sum()
        rank = int((q > q[names.index(stated)]).sum()) + 1
        results.append(check("Details fit the photo", "pass" if rank <= 3 else "warn",
                             f"The photo looks like {names[int(q.argmax())].lower()}; you said {stated.lower()} (rank {rank} of {len(names)})."))
    accepted = all(r["status"] != "fail" for r in results)
    return {"accepted": accepted, "checks": results, "vectors": (img_vec, found)}
