"""
Museum Explorer - JSON API for the React website (replaces the old demo_web.py page).

The website (frontend/, React) talks to this server only through /api/... requests. This server also
serves the built website (frontend/dist) so everything runs from one address: http://localhost:8000

What it does
    feed        home page grid ("Recommended for you" when signed in, otherwise a daily mix), filter chips
    search      by words (TF-IDF) or by meaning (MiniLM + CLIP)
    photo       search by photo (DINOv2 + trained verifier, 90.8% held-out accuracy)
    artifact    one artifact + "Up next" related artifacts (best method, Method C) + likes
    accounts    sign up / log in (PBKDF2-SHA256 salted hashes, HttpOnly session cookie), SQLite data/app.db
    history     views and searches (signed-in only), likes
    contribute  visitors add an artifact; AI verification (verify_contribution.py) decides; accepted
                artifacts join the live collection with an optional "Contributed by <name>"

Method comparison (A/B/C/D) is research, kept in evaluate.py and the report; visitors see one list.
Run:  python backend/server/api_server.py
"""
import base64
import hashlib
import hmac
import io
import json
import os

# The website runs the AI models on the processor (CPU), not the graphics card. One search needs only
# one small model call (well under a second on the CPU), and the CPU keeps working after the laptop
# sleeps; a GPU context can break after sleep ("CUDA error: unknown error"). Training stays on the GPU.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import traceback
import math
import mimetypes
import random
import secrets
import sqlite3
import threading
import time
from datetime import date
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import pandas as pd
from PIL import Image

from build_dataset import normalise_material, period_band
from build_dataset_v2 import focus_of
from photo_search import PhotoSearch
from recommender import DATA, ROOT, TEXT_MODEL, Recommender
from verify_contribution import verify

PORT = 8000
USERNAME = __import__("re").compile(r"[\w.@+-]{3,64}")   # a name or an email address
BEST_METHOD = "C"                      # the method visitors see (update after the blind evaluation)
DB = ROOT / "data" / "app.db"
IMAGES = ROOT / "data" / "images"
DIST = ROOT / "frontend" / "dist"
MAX_BODY = 12 * 1024 * 1024
DAY = 86400
PAGE = 24
MODEL_LOCK = threading.Lock()
DATA_LOCK = threading.Lock()

print("Loading the collection and the AI models (about 20 seconds)...")
rec = Recommender(pd.read_csv(DATA, low_memory=False))
photo = PhotoSearch(rec)
rec._model(TEXT_MODEL)


# ====================================================================== database
def db():
    con = sqlite3.connect(DB, timeout=10)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with db() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
            salt BLOB NOT NULL, pw_hash BLOB NOT NULL, created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, action TEXT NOT NULL,
            artifact INTEGER, query TEXT, ts REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS likes(user_id INTEGER NOT NULL, artifact INTEGER NOT NULL, ts REAL NOT NULL,
            PRIMARY KEY(user_id, artifact));
        CREATE TABLE IF NOT EXISTS contributions(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, artifact_id TEXT,
            data TEXT NOT NULL, show_name INTEGER NOT NULL, status TEXT NOT NULL, checks TEXT NOT NULL,
            text_vec BLOB, clip_vec BLOB, dino_vec BLOB, created REAL NOT NULL);
        CREATE INDEX IF NOT EXISTS events_user ON events(user_id, ts);
        """)
        cols = {r[1] for r in con.execute("PRAGMA table_info(contributions)")}
        if "ai_description" not in cols:                       # added 28 Nov: AI text for contributions
            con.execute("ALTER TABLE contributions ADD COLUMN ai_description TEXT")
        if "display_name" not in {r[1] for r in con.execute("PRAGMA table_info(users)")}:
            con.execute("ALTER TABLE users ADD COLUMN display_name TEXT")   # the public name the user chooses


def load_contributions():
    """Accepted contributions are part of the collection after a restart too."""
    with db() as con:
        rows = con.execute("""SELECT c.*, u.username, u.display_name FROM contributions c JOIN users u ON u.id = c.user_id
                              WHERE status = 'accepted' ORDER BY c.id""").fetchall()
    for r in rows:
        vec = lambda b: np.frombuffer(b, dtype=np.float32)
        data = json.loads(r["data"])
        row = contribution_row(data, r["artifact_id"], public_name(r), r["show_name"])
        row["ai_description"] = r["ai_description"]
        index = rec.add_artifact(row, vec(r["text_vec"]), vec(r["clip_vec"]), vec(r["dino_vec"]))
        if not row["description"] and not r["ai_description"]:
            describe_later(r["id"], index, row)                    # backfill: write the missing AI description
    if rows:
        print(f"{len(rows)} community contributions loaded.")


# ====================================================================== AI description for contributions
DESCRIBING = set()          # artifact indexes whose AI description is being written right now
DESCRIBE_LOCK = threading.Lock()   # one description at a time (the model needs ~5 GB of GPU memory)


def describe_later(contribution_id, index, row):
    """Write an AI description in the background (separate process: fresh GPU connection, or CPU)."""
    import subprocess
    import sys
    DESCRIBING.add(index)
    facts = {k: row.get(k) for k in ["id", "title", "type", "culture", "material", "material_raw", "date_label", "period"]}

    def job():
        try:
            with DESCRIBE_LOCK:
                env = {**os.environ}
                env.pop("CUDA_VISIBLE_DEVICES", None)               # the helper may use the GPU
                out = subprocess.run([sys.executable, str(ROOT / "backend" / "ai_models" / "describe_artifact.py"), json.dumps(facts)],
                                     capture_output=True, text=True, timeout=900, env=env, cwd=str(ROOT / "backend" / "ai_models"))
            text = json.loads(out.stdout.strip().splitlines()[-1])["ai_description"]
            with DATA_LOCK:
                rec.df.at[index, "ai_description"] = text
            with db() as con:
                con.execute("UPDATE contributions SET ai_description=? WHERE id=?", (text, contribution_id))
            print(f"AI description written for {facts['id']}")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        finally:
            DESCRIBING.discard(index)

    threading.Thread(target=job, daemon=True).start()


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)


def user_history(user_id):
    now = time.time()
    with db() as con:
        views = con.execute("""SELECT artifact, MAX(ts) t FROM events WHERE user_id=? AND action='view'
                               GROUP BY artifact ORDER BY t DESC LIMIT 100""", (user_id,)).fetchall()
        likes = con.execute("SELECT artifact, ts t FROM likes WHERE user_id=?", (user_id,)).fetchall()
    liked = {r["artifact"] for r in likes}
    n = len(rec.df)
    hist = [(r["artifact"], "like", (now - r["t"]) / DAY) for r in likes if r["artifact"] < n]
    hist += [(r["artifact"], "view", (now - r["t"]) / DAY) for r in views if r["artifact"] not in liked and r["artifact"] < n]
    return hist


def like_counts(ids):
    if not ids:
        return {}
    with db() as con:
        q = f"SELECT artifact, COUNT(*) n FROM likes WHERE artifact IN ({','.join('?' * len(ids))}) GROUP BY artifact"
        return {r["artifact"]: r["n"] for r in con.execute(q, list(ids))}


# ====================================================================== JSON helpers
def clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or v == "none":
        return None
    return v.item() if hasattr(v, "item") else v


def card(i, score=None):
    r = rec.df.loc[i]
    out = {k: clean(r.get(k)) for k in ["title", "culture", "material", "date_label", "museum", "focus", "type",
                                        "culture_ai", "material_ai", "contributor"]}
    out["index"] = int(i)
    out["image"] = f"/img/{r['id']}.jpg" if (IMAGES / f"{r['id']}.jpg").exists() else clean(r.get("image_url"))
    for f in ["culture", "material"]:
        if out[f] in (None, "Unknown", "Other") and out.get(f"{f}_ai"):
            out[f], out[f"{f}_is_ai"] = out[f"{f}_ai"], True
    if score is not None:
        out["score"] = round(float(score), 3)
    return out


def full(i, user):
    r = rec.df.loc[i]
    out = card(i)
    out.update({k: clean(r.get(k)) for k in ["description", "ai_description", "period", "gallery", "museum_url",
                                             "licence", "department"]})
    out["likes"] = like_counts([int(i)]).get(int(i), 0)
    out["ai_pending"] = int(i) in DESCRIBING            # the AI description is still being written
    out["liked"] = False
    if user:
        with db() as con:
            out["liked"] = con.execute("SELECT 1 FROM likes WHERE user_id=? AND artifact=?", (user["id"], int(i))).fetchone() is not None
    return out


# ====================================================================== feed
FILTERS = {
    "turkey": lambda d: d["focus"].eq("Turkey"),
    "cyprus": lambda d: d["focus"].eq("Cyprus"),
    "ceramic": lambda d: rec.label("material").eq("Ceramic"),
    "textile": lambda d: rec.label("material").eq("Textile"),
    "metal": lambda d: rec.label("material").isin(["Bronze", "Iron/Steel", "Silver", "Gold", "Copper/Brass"]),
    "stone": lambda d: rec.label("material").eq("Stone"),
    "glass": lambda d: rec.label("material").eq("Glass"),
    "ancient": lambda d: d["period"].isin(["Before 1000 BCE", "1000 BCE – 1 CE"]),
    "ottoman": lambda d: d["focus"].eq("Turkey") & d["year_start"].between(1299, 1923),
    "community": lambda d: d["museum"].eq("Community contribution"),
}


def feed(user, filt, offset):
    if filt == "foryou":
        hist = user_history(user["id"]) if user else []
        if hist:
            recs = rec.for_visitor(hist, BEST_METHOD, k=offset + PAGE)
            return [card(i, s) for i, s in recs[offset:offset + PAGE]], "Recommended for you"
        filt = "all"
    if filt == "popular":
        with db() as con:
            rows = con.execute("SELECT artifact, COUNT(*) n FROM likes GROUP BY artifact ORDER BY n DESC LIMIT ? OFFSET ?",
                               (PAGE, offset)).fetchall()
        return [card(r["artifact"]) for r in rows if r["artifact"] < len(rec.df)], "Most liked"
    mask = rec.has_image.copy()
    if filt in FILTERS:
        mask &= FILTERS[filt](rec.df).fillna(False).to_numpy()
    ids = np.flatnonzero(mask)
    order = list(ids)
    random.Random(date.today().toordinal() * 31 + sum(map(ord, filt))).shuffle(order)   # a new mix every day
    return [card(i) for i in order[offset:offset + PAGE]], None


# ====================================================================== contributions
DISPLAY_NAME = __import__("re").compile(r"[\w .'-]{2,40}")


def name_taken(column, value, except_user=None):
    """Usernames and display names must be unique, ignoring upper/lower case ("Rafay" = "rafay")."""
    with db() as con:
        row = con.execute(f"SELECT id FROM users WHERE lower({column}) = lower(?) AND id IS NOT ?", (value, except_user)).fetchone()
    return row is not None


def public_name(user):
    """The name shown on contributions: the display name the user chose (never their email)."""
    name = user["display_name"] if "display_name" in user.keys() else None
    return name or user["username"].split("@")[0]


def contribution_row(data, artifact_id, username, show_name):
    year = data.get("year")
    year = int(year) if str(year).lstrip("-").isdigit() else None
    title, desc = data["title"].strip(), (data.get("description") or "").strip() or None
    material_raw = data.get("material", "")
    return {
        "id": artifact_id, "museum": "Community contribution", "title": title, "description": desc,
        "text": ". ".join(x for x in [title, data.get("type", ""), desc or ""] if x),
        "culture": (data.get("culture") or "Unknown").strip(), "material": normalise_material(material_raw),
        "period": period_band(year) if year is not None else "Unknown", "century": None,
        "type": data.get("type") or None, "department": None, "date_label": data.get("date_label", ""),
        "year_start": year, "year_end": year, "culture_raw": data.get("culture"), "material_raw": material_raw,
        "image_url": None, "museum_url": data["source_url"], "gallery": None,
        "focus": focus_of(pd.Series([f"{data.get('culture', '')} {title}"])).iloc[0] or None,
        "public_domain": None, "licence": "Contributed by a visitor; see the official source",
        "contributor": username if show_name else None,      # the public display name
    }


def contribute(user, data):
    raw = base64.b64decode(data.pop("image", "").split(",")[-1])
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    with MODEL_LOCK:
        result = verify(data, image, rec, photo)
    img_vec, _ = result.pop("vectors")
    show = bool(data.get("show_name"))
    with db() as con:
        cid = con.execute("INSERT INTO contributions(user_id, data, show_name, status, checks, created) VALUES (?,?,?,?,?,?)",
                          (user["id"], json.dumps(data), int(show), "pending", json.dumps(result["checks"]), time.time())).lastrowid
    if not result["accepted"]:
        with db() as con:
            con.execute("UPDATE contributions SET status='rejected' WHERE id=?", (cid,))
        return {**result, "artifact": None}
    artifact_id = f"contrib-{cid}"
    image.thumbnail((512, 512))
    image.save(IMAGES / f"{artifact_id}.jpg", quality=90)
    row = contribution_row(data, artifact_id, public_name(user), show)
    with MODEL_LOCK:
        text_vec = rec._model(TEXT_MODEL).encode([row["text"]], normalize_embeddings=True)[0].astype(np.float32)
        dino_vec, clip_vec = photo.vectors(image)
    with DATA_LOCK:
        index = rec.add_artifact(row, text_vec, clip_vec.astype(np.float32), dino_vec.astype(np.float32))
    with db() as con:
        con.execute("""UPDATE contributions SET status='accepted', artifact_id=?, text_vec=?, clip_vec=?, dino_vec=?
                       WHERE id=?""", (artifact_id, text_vec.tobytes(), clip_vec.astype(np.float32).tobytes(),
                                       dino_vec.astype(np.float32).tobytes(), cid))
    if not row["description"]:
        describe_later(cid, index, row)          # no description given: the AI writes one (marked as AI)
    return {**result, "artifact": index}


# ====================================================================== HTTP
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send(self, body, ctype="application/json", status=200, headers=()):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def json(self, obj, status=200, headers=()):
        self.send(json.dumps(obj), "application/json; charset=utf-8", status, headers)

    def user(self):
        c = SimpleCookie(self.headers.get("Cookie", ""))
        if "session" not in c:
            return None
        with db() as con:
            return con.execute("""SELECT users.id, users.username, users.display_name FROM sessions JOIN users ON users.id = sessions.user_id
                                  WHERE token=?""", (c["session"].value,)).fetchone()

    def body(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > MAX_BODY:
            raise ValueError("too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def cookie(self, token, age=30 * DAY):
        return ("Set-Cookie", f"session={token}; HttpOnly; SameSite=Lax; Path=/; Max-Age={age}")

    def log_event(self, user, action, artifact=None, query=None):
        if not user:
            return
        with db() as con:
            last = con.execute("SELECT action, artifact, ts FROM events WHERE user_id=? ORDER BY ts DESC LIMIT 1", (user["id"],)).fetchone()
            if action == "view" and last and last["action"] == "view" and last["artifact"] == artifact and time.time() - last["ts"] < 600:
                return
            con.execute("INSERT INTO events(user_id, action, artifact, query, ts) VALUES (?,?,?,?,?)",
                        (user["id"], action, artifact, query, time.time()))

    # ------------------------------------------------------------------ GET
    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        path = url.path
        user = self.user()
        try:
            if path.startswith("/api/"):
                return self.api_get(path, q, user)
            if path.startswith("/img/"):
                f = IMAGES / Path(unquote(path[5:])).name
                if f.suffix == ".jpg" and f.exists():
                    return self.send(f.read_bytes(), "image/jpeg", headers=[("Cache-Control", "max-age=604800")])
                return self.send("not found", "text/plain", 404)
            return self.static(path)
        except (KeyError, ValueError, IndexError):
            self.json({"error": "bad request"}, 400)
        except Exception as e:  # noqa: BLE001 - never drop the connection: always answer with a message
            self.fail(e)

    def fail(self, e):
        traceback.print_exc()
        try:
            self.json({"error": f"Something went wrong on the server ({type(e).__name__}). Please try again."}, 500)
        except OSError:
            pass

    def static(self, path):
        f = (DIST / path.lstrip("/")).resolve()
        if not str(f).startswith(str(DIST.resolve())) or not f.is_file():
            f = DIST / "index.html"                   # single-page app: React handles the route
        if not f.exists():
            return self.send("Website not built yet: run  npm run build  in frontend/", "text/plain", 503)
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        cache = [("Cache-Control", "max-age=31536000, immutable")] if "/assets/" in str(f).replace("\\", "/") else []
        self.send(f.read_bytes(), ctype, headers=cache)

    def api_get(self, path, q, user):
        if path == "/api/me":
            return self.json({"user": user["username"] if user else None,
                              "display_name": public_name(user) if user else None,
                              "has_display_name": bool(user and user["display_name"]),
                              "count": len(rec.df), "with_photo": int(rec.has_image.sum())})   # live collection size
        if path == "/api/feed":
            items, title = feed(user, q.get("filter", "all"), int(q.get("offset", 0)))
            return self.json({"items": items, "title": title})
        if path == "/api/search":
            text = q.get("q", "").strip()[:200]
            k = 400 if q.get("focus") else 48
            with MODEL_LOCK:
                hits = rec.search_meaning(text, k) if q.get("mode") == "meaning" else rec.search(text, k)
            if q.get("focus") in ("Turkey", "Cyprus"):
                hits = [(i, s) for i, s in hits if rec.df.at[i, "focus"] == q["focus"]]
            self.log_event(user, "search", query=text)
            return self.json({"items": [card(i, s) for i, s in hits[:48]]})
        if path.startswith("/api/artifact/"):
            i = int(path.rsplit("/", 1)[1])
            if not 0 <= i < len(rec.df):
                return self.json({"error": "not found"}, 404)
            self.log_event(user, "view", artifact=i)
            related = rec.similar(i, BEST_METHOD, k=5)            # the Top 5 similar artifacts
            labels = {f: rec.label(f) for f in ("culture", "material", "period")}
            shared = lambda j: sum(labels[f].iat[i] == labels[f].iat[j] for f in labels)
            return self.json({"artifact": full(i, user),
                              "related": [card(j, s) | {"rank": r + 1, "matches": int(shared(j))}
                                          for r, (j, s) in enumerate(related)]})
        if path == "/api/history":
            if not user:
                return self.json({"error": "login"}, 401)
            with db() as con:
                ev = con.execute("SELECT action, artifact, query, ts FROM events WHERE user_id=? ORDER BY ts DESC LIMIT 200",
                                 (user["id"],)).fetchall()
            return self.json({"items": [{"action": e["action"], "query": e["query"], "ts": e["ts"],
                                         "artifact": card(e["artifact"]) if e["artifact"] is not None and e["artifact"] < len(rec.df) else None}
                                        for e in ev]})
        if path == "/api/likes":
            if not user:
                return self.json({"error": "login"}, 401)
            with db() as con:
                rows = con.execute("SELECT artifact FROM likes WHERE user_id=? ORDER BY ts DESC", (user["id"],)).fetchall()
            return self.json({"items": [card(r["artifact"]) for r in rows if r["artifact"] < len(rec.df)]})
        if path == "/api/contributions":
            if not user:
                return self.json({"error": "login"}, 401)
            with db() as con:
                rows = con.execute("SELECT id, data, status, checks, artifact_id, created FROM contributions WHERE user_id=? ORDER BY id DESC",
                                   (user["id"],)).fetchall()
            ids = {a: i for i, a in zip(rec.df.index, rec.df["id"]) if str(a).startswith("contrib-")}
            return self.json({"items": [{"id": r["id"], "title": json.loads(r["data"]).get("title"), "status": r["status"],
                                         "checks": json.loads(r["checks"]), "created": r["created"],
                                         "artifact": card(ids[r["artifact_id"]]) if r["artifact_id"] in ids else None} for r in rows]})
        return self.json({"error": "not found"}, 404)

    # ------------------------------------------------------------------ POST / DELETE
    def do_POST(self):
        path = urlparse(self.path).path
        user = self.user()
        try:
            data = self.body()
            if path in ("/api/signup", "/api/login"):
                return self.auth(path, data)
            if path == "/api/logout":
                c = SimpleCookie(self.headers.get("Cookie", ""))
                if "session" in c:
                    with db() as con:
                        con.execute("DELETE FROM sessions WHERE token=?", (c["session"].value,))
                return self.json({"ok": True}, headers=[self.cookie("", 0)])
            if path == "/api/photo":
                try:
                    img = Image.open(io.BytesIO(base64.b64decode(data["image"].split(",")[-1])))
                    img.load()
                except OSError:
                    return self.json({"error": "That file is not a photo we can read. Try a JPG or PNG."}, 400)
                with MODEL_LOCK:
                    r = photo.search(img)
                self.log_event(user, "search", artifact=r["best"] if r["found"] else None, query="photo search")
                return self.json({"found": r["found"], "confidence": round(r["confidence"], 3),
                                  "match": full(r["best"], user) if r["found"] else None,
                                  "items": [card(i, s) for i, s in r["similar"]]})
            if not user:
                return self.json({"error": "login"}, 401)
            if path == "/api/profile":
                name = " ".join(str(data.get("display_name", "")).split())
                if not DISPLAY_NAME.fullmatch(name):
                    return self.json({"error": "Display name: 2 to 40 characters (letters, digits, spaces, . ' - _)."}, 400)
                if name_taken("display_name", name, user["id"]):
                    return self.json({"error": f"The display name “{name}” is already taken. Please choose another one."}, 400)
                with db() as con:
                    con.execute("UPDATE users SET display_name=? WHERE id=?", (name, user["id"]))
                    shown = {r[0] for r in con.execute(
                        "SELECT artifact_id FROM contributions WHERE user_id=? AND status='accepted' AND show_name=1", (user["id"],))}
                with DATA_LOCK:                                   # update the name on their artifacts right away
                    rec.df.loc[rec.df["id"].isin(shown), "contributor"] = name
                return self.json({"display_name": name})
            if path == "/api/like":
                i = int(data["index"])
                if not 0 <= i < len(rec.df):
                    raise ValueError
                with db() as con:
                    if data.get("like", True):
                        con.execute("INSERT OR REPLACE INTO likes VALUES (?,?,?)", (user["id"], i, time.time()))
                    else:
                        con.execute("DELETE FROM likes WHERE user_id=? AND artifact=?", (user["id"], i))
                return self.json({"liked": bool(data.get("like", True)), "likes": like_counts([i]).get(i, 0)})
            if path == "/api/contribute":
                return self.json(contribute(user, data))
            return self.json({"error": "not found"}, 404)
        except (KeyError, ValueError, json.JSONDecodeError):
            return self.json({"error": "bad request"}, 400)
        except Exception as e:  # noqa: BLE001
            return self.fail(e)

    def do_DELETE(self):
        user = self.user()
        if urlparse(self.path).path == "/api/history" and user:
            with db() as con:
                con.execute("DELETE FROM events WHERE user_id=?", (user["id"],))
            return self.json({"ok": True})
        return self.json({"error": "not found"}, 404)

    def auth(self, path, data):
        name, pw = str(data.get("username", "")).strip(), str(data.get("password", ""))
        if path == "/api/signup":
            if not USERNAME.fullmatch(name):
                return self.json({"error": "Username or email: 3 to 64 characters (letters, digits and . _ - @ +), no spaces."}, 400)
            if len(pw) < 6:
                return self.json({"error": "Password: at least 6 characters"}, 400)
            display = " ".join(str(data.get("display_name", "")).split())
            if not DISPLAY_NAME.fullmatch(display):
                return self.json({"error": "Display name: 2 to 40 characters (letters, digits, spaces, . ' - _)."}, 400)
            if name_taken("username", name):
                return self.json({"error": "That username or email is already registered. Sign in instead, or choose another one."}, 400)
            if name_taken("display_name", display):
                return self.json({"error": f"The display name “{display}” is already taken. Please choose another one."}, 400)
            salt = secrets.token_bytes(16)
            try:
                with db() as con:
                    uid = con.execute("INSERT INTO users(username, salt, pw_hash, created, display_name) VALUES (?,?,?,?,?)",
                                      (name, salt, hash_password(pw, salt), time.time(), display)).lastrowid
            except sqlite3.IntegrityError:
                return self.json({"error": "That username or email is already registered."}, 400)
        else:
            with db() as con:
                row = con.execute("SELECT * FROM users WHERE lower(username) = lower(?)", (name,)).fetchone()
            if not row or not hmac.compare_digest(row["pw_hash"], hash_password(pw, row["salt"])):
                return self.json({"error": "Wrong username or password"}, 400)
            uid = row["id"]
        token = secrets.token_urlsafe(32)
        with db() as con:
            con.execute("INSERT INTO sessions VALUES (?,?,?)", (token, uid, time.time()))
        return self.json({"user": name}, headers=[self.cookie(token)])

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    init_db()
    load_contributions()
    print(f"Museum Explorer API + website: http://localhost:{PORT}   (stop with Ctrl + C)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
