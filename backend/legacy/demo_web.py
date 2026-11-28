"""
Museum explorer - the web app (Python standard library + SQLite, nothing new to install).

What a visitor can do:
  * Search by words (TF-IDF) or by MEANING (Method C: MiniLM + CLIP), with a Cyprus & Turkey filter.
  * Search by PHOTO: upload a picture -> "this artifact is in our collection" or the most similar ones.
  * Open an artifact: real photo, details, link to the museum, top 5 similar with Method A, B or C.
  * Create an account and log in. Everything they do is saved in SQLite (data/app.db):
        views, likes and searches  ->  "My history"
  * "Recommended for you": a visitor profile built from what they viewed (weight 1) and
    liked (weight 3), newer actions count more (14-day half-life), plus galleries to visit.

Accounts in one paragraph (for the report):
  Passwords are never stored. We store a random 16-byte "salt" and the PBKDF2-SHA256 hash of
  salt + password (200,000 rounds), the method recommended by NIST SP 800-132. After logging in the
  browser gets a random session token in an HttpOnly cookie; the server looks the token up in the
  sessions table to know who is asking.

Run:   python backend/legacy/demo_web.py
Open:  http://localhost:8000      (stop the server with Ctrl + C)
"""
import hashlib
import hmac
import io
import json
import math
import secrets
import sqlite3
import threading
import time
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pandas as pd

from recommender import DATA, MATCH_THRESHOLD, ROOT, Recommender

rec = Recommender(pd.read_csv(DATA))
PORT = 8000
DB = ROOT / "data" / "app.db"
IMAGES = ROOT / "data" / "images"
MODEL_LOCK = threading.Lock()          # the deep-learning models are loaded once, used one at a time
MAX_UPLOAD = 10 * 1024 * 1024          # 10 MB photo limit
DAY = 86400
IDS = set(rec.df["id"])                # photos are saved as data/images/<artifact id>.jpg


# ====================================================================== database
def db():
    con = sqlite3.connect(DB, timeout=10)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with db() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
            salt BLOB NOT NULL, pw_hash BLOB NOT NULL, created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions(
            token TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS events(              -- views and searches
            id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
            action TEXT NOT NULL, artifact INTEGER, query TEXT, ts REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS likes(
            user_id INTEGER NOT NULL REFERENCES users(id), artifact INTEGER NOT NULL, ts REAL NOT NULL,
            PRIMARY KEY(user_id, artifact));
        CREATE INDEX IF NOT EXISTS events_user ON events(user_id, ts);
        """)


def hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)


def signup(username: str, password: str):
    username = username.strip()
    if not (3 <= len(username) <= 30) or not username.replace("_", "").isalnum():
        return None, "Username: 3-30 letters, digits or _"
    if len(password) < 6:
        return None, "Password: at least 6 characters"
    salt = secrets.token_bytes(16)
    try:
        with db() as con:
            cur = con.execute("INSERT INTO users(username, salt, pw_hash, created) VALUES (?,?,?,?)",
                              (username, salt, hash_password(password, salt), time.time()))
            return cur.lastrowid, None
    except sqlite3.IntegrityError:
        return None, "That username is taken"


def login(username: str, password: str):
    with db() as con:
        row = con.execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
    if row and hmac.compare_digest(row["pw_hash"], hash_password(password, row["salt"])):
        return row["id"]
    return None


def new_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    with db() as con:
        con.execute("INSERT INTO sessions VALUES (?,?,?)", (token, user_id, time.time()))
    return token


def log_event(user, action, artifact=None, query=None):
    if user:
        with db() as con:
            last = con.execute("SELECT action, artifact, ts FROM events WHERE user_id = ? ORDER BY ts DESC LIMIT 1",
                               (user["id"],)).fetchone()
            if (action == "view" and last and last["action"] == "view" and last["artifact"] == artifact
                    and time.time() - last["ts"] < 600):
                return          # same artifact re-opened (e.g. switching method): count the view once
            con.execute("INSERT INTO events(user_id, action, artifact, query, ts) VALUES (?,?,?,?,?)",
                        (user["id"], action, artifact, query, time.time()))


def liked_set(user):
    if not user:
        return set()
    with db() as con:
        return {r[0] for r in con.execute("SELECT artifact FROM likes WHERE user_id = ?", (user["id"],))}


def visitor_history(user_id: int):
    """The visitor's actions as (artifact, 'view'/'like', days_ago) for Recommender.for_visitor.
    Each artifact counts once per action type, at its most recent time."""
    now = time.time()
    with db() as con:
        views = con.execute("""SELECT artifact, MAX(ts) t FROM events WHERE user_id = ? AND action = 'view'
                               GROUP BY artifact ORDER BY t DESC LIMIT 100""", (user_id,)).fetchall()
        likes = con.execute("SELECT artifact, ts t FROM likes WHERE user_id = ?", (user_id,)).fetchall()
    liked = {r["artifact"] for r in likes}
    history = [(r["artifact"], "like", (now - r["t"]) / DAY) for r in likes]
    history += [(r["artifact"], "view", (now - r["t"]) / DAY) for r in views if r["artifact"] not in liked]
    return history


# ====================================================================== JSON helpers
def clean(value):
    """Turn pandas values into plain JSON values (empty cells become None)."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or value == "none":
        return None
    return value.item() if hasattr(value, "item") else value


def card(i, score=None, why=None, liked=frozenset()):
    r = rec.df.loc[i]
    cols = ["title", "culture", "material", "period", "date_label", "image_url", "museum_url", "gallery", "museum", "focus",
            "culture_ai", "material_ai"]
    out = {k: clean(r[k]) if k in rec.df.columns else None for k in cols}
    out["index"] = int(i)
    if (IMAGES / f"{r['id']}.jpg").exists():
        out["image_url"] = f"/img/{r['id']}.jpg"      # local copy: faster and works offline
    out["liked"] = int(i) in liked
    if score is not None:
        out["score"] = round(score, 3)
    if why is not None:
        out["why"] = why
    return out


# ====================================================================== web server
class Handler(BaseHTTPRequestHandler):
    def send(self, body, content_type="application/json", status=200, headers=()):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type + ("; charset=utf-8" if content_type.startswith(("text", "application/json")) else ""))
        self.send_header("Content-Length", str(len(data)))
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def json(self, obj, status=200, headers=()):
        self.send(json.dumps(obj), status=status, headers=headers)

    def user(self):
        """Who is asking? Look the session cookie up in SQLite."""
        cookie = SimpleCookie(self.headers.get("Cookie", ""))
        if "session" not in cookie:
            return None
        with db() as con:
            return con.execute("""SELECT users.id, users.username FROM sessions JOIN users ON users.id = sessions.user_id
                                  WHERE token = ?""", (cookie["session"].value,)).fetchone()

    def body(self, limit=100_000):
        n = int(self.headers.get("Content-Length", 0))
        if n > limit:
            raise ValueError("too large")
        return self.rfile.read(n)

    @staticmethod
    def session_cookie(token, max_age=30 * DAY):
        return ("Set-Cookie", f"session={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age={max_age}")

    # ------------------------------------------------------------------ GET
    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        user = self.user()
        try:
            if url.path == "/":
                self.send(PAGE, "text/html")
            elif url.path.startswith("/img/"):
                name = url.path[5:]
                path = IMAGES / name
                if name.removesuffix(".jpg") in IDS and path.exists():
                    self.send(path.read_bytes(), "image/jpeg", headers=[("Cache-Control", "max-age=86400")])
                else:
                    self.send("not found", "text/plain", 404)
            elif url.path == "/api/me":
                self.json({"user": user["username"] if user else None, "method_c": rec.has_deep,
                           "method_d": bool(getattr(rec, "has_ai_text", False))})
            elif url.path == "/api/search":
                self.search(q, user)
            elif url.path == "/api/artifact":
                i = int(q["i"])
                if not 0 <= i < len(rec.df):
                    raise ValueError
                method = q.get("method", "B")
                if method == "C" and not rec.has_deep:
                    method = "B"
                log_event(user, "view", artifact=i)
                liked = liked_set(user)
                similar = [card(j, s, rec.explain(i, j), liked) for j, s in rec.similar(i, method)]
                ai = clean(rec.df.at[i, "ai_description"]) if "ai_description" in rec.df.columns else None
                self.json({"artifact": {**card(i, liked=liked), "description": clean(rec.df.at[i, "description"]),
                                        "ai_description": ai},
                           "similar": similar, "method": method})
            elif url.path == "/api/foryou":
                self.for_you(q, user)
            elif url.path == "/api/history":
                self.history(user)
            else:
                self.json({"error": "not found"}, 404)
        except (KeyError, ValueError):
            self.json({"error": "bad request"}, 400)

    def search(self, q, user):
        text = q.get("q", "").strip()[:200]
        only_focus = q.get("focus") == "1"
        meaning = q.get("mode") == "meaning" and rec.has_deep
        k = 400 if only_focus else 12
        if meaning:
            with MODEL_LOCK:
                hits = rec.search_meaning(text, k=k)
        else:
            hits = rec.search(text, k=k)
        if only_focus:
            hits = [(i, s) for i, s in hits if clean(rec.df.at[i, "focus"])]
        log_event(user, "search", query=("meaning: " if meaning else "") + text)
        liked = liked_set(user)
        self.json([card(i, s, liked=liked) for i, s in hits[:12]])

    def for_you(self, q, user):
        if not user:
            return self.json({"error": "login"}, 401)
        history = visitor_history(user["id"])
        if not history:
            return self.json({"items": [], "galleries": [], "based_on": 0})
        method = q.get("method", "C" if rec.has_deep else "B")
        if method == "C" and not rec.has_deep:
            method = "B"
        liked = liked_set(user)
        items = [card(i, s, liked=liked) for i, s in rec.for_visitor(history, method, k=10)]
        galleries = [{"gallery": g, "count": int(n)} for g, n in rec.galleries_for_visitor(history)]
        self.json({"items": items, "galleries": galleries, "based_on": len(history), "method": method,
                   "likes": sum(a == "like" for _, a, _ in history)})

    def history(self, user):
        if not user:
            return self.json({"error": "login"}, 401)
        with db() as con:
            ev = con.execute("SELECT action, artifact, query, ts FROM events WHERE user_id = ? ORDER BY ts DESC LIMIT 60",
                             (user["id"],)).fetchall()
            lk = con.execute("SELECT artifact, ts FROM likes WHERE user_id = ? ORDER BY ts DESC", (user["id"],)).fetchall()
        liked = {r["artifact"] for r in lk}
        self.json({
            "likes": [card(r["artifact"], liked=liked) for r in lk],
            "events": [{"action": r["action"], "query": r["query"], "ts": r["ts"],
                        "artifact": card(r["artifact"], liked=liked) if r["artifact"] is not None else None}
                       for r in ev],
        })

    # ------------------------------------------------------------------ POST
    def do_POST(self):
        url = urlparse(self.path)
        user = self.user()
        try:
            if url.path == "/api/photo":
                return self.photo(user)
            data = json.loads(self.body() or b"{}")
            if url.path in ("/api/signup", "/api/login"):
                name, pw = str(data.get("username", "")), str(data.get("password", ""))
                if url.path == "/api/signup":
                    uid, err = signup(name, pw)
                else:
                    uid, err = login(name, pw), "Wrong username or password"
                if not uid:
                    return self.json({"error": err}, 400)
                self.json({"user": name.strip()}, headers=[self.session_cookie(new_session(uid))])
            elif url.path == "/api/logout":
                cookie = SimpleCookie(self.headers.get("Cookie", ""))
                if "session" in cookie:
                    with db() as con:
                        con.execute("DELETE FROM sessions WHERE token = ?", (cookie["session"].value,))
                self.json({"ok": True}, headers=[self.session_cookie("", 0)])
            elif url.path == "/api/like":
                if not user:
                    return self.json({"error": "login"}, 401)
                i = int(data["i"])
                if not 0 <= i < len(rec.df):
                    raise ValueError
                with db() as con:
                    if data.get("like", True):
                        con.execute("INSERT OR REPLACE INTO likes VALUES (?,?,?)", (user["id"], i, time.time()))
                    else:
                        con.execute("DELETE FROM likes WHERE user_id = ? AND artifact = ?", (user["id"], i))
                self.json({"liked": bool(data.get("like", True))})
            else:
                self.json({"error": "not found"}, 404)
        except (KeyError, ValueError, json.JSONDecodeError):
            self.json({"error": "bad request"}, 400)

    def photo(self, user):
        """Search by photo: the browser sends the raw image bytes."""
        from PIL import Image, UnidentifiedImageError
        if not rec.has_deep:
            return self.json({"error": "Photo search needs build_embeddings.py to have run."}, 400)
        try:
            image = Image.open(io.BytesIO(self.body(limit=MAX_UPLOAD))).convert("RGB")
        except (UnidentifiedImageError, OSError):
            return self.json({"error": "That file is not a photo we can read."}, 400)
        with MODEL_LOCK:
            result = rec.find_by_image(image)
        match = result["best"] if result["found"] else None
        log_event(user, "search", artifact=match, query="photo upload")
        liked = liked_set(user)
        self.json({"match": card(match, result["best_score"], liked=liked) if match is not None else None,
                   "best": round(result["best_score"], 3), "threshold": MATCH_THRESHOLD,
                   "items": [card(i, s, f"photo similarity {s:.2f}", liked) for i, s in result["similar"]]})

    def log_message(self, *args):  # keep the terminal quiet
        pass


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Museum explorer</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#121315;--panel:#1b1c1f;--line:#2c2e33;--ink:#f1f0ec;--muted:#a3a5ab;--blue:#2f7be0;--green:#3fb96a;--greenbg:#16301f;--amber:#e8a33d;--amberbg:#3a2a12;--red:#e5626a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:system-ui,Segoe UI,Arial,sans-serif}
.wrap{max-width:1200px;margin:0 auto;padding:24px}
header{display:flex;gap:18px;align-items:center;flex-wrap:wrap}
h1{font-size:24px;margin:0;white-space:nowrap}
.acct{margin-left:auto;display:flex;gap:10px;align-items:center;color:var(--muted);font-size:14px}
nav{display:flex;gap:6px;margin-top:18px;border-bottom:1.5px solid var(--line)}
nav button{background:transparent;color:var(--muted);border-radius:0;padding:10px 14px;font-weight:500;border-bottom:2px solid transparent}
nav button.on{color:var(--ink);border-bottom-color:var(--blue);font-weight:700}
form.s{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:18px}
label.f{display:flex;gap:6px;align-items:center;color:var(--muted);font-size:14px;white-space:nowrap}
.noimg{height:150px;display:flex;align-items:center;justify-content:center;color:var(--muted);font-size:13px;background:#2a2b2e;border-radius:10px}
.photo .noimg{height:300px}
.pill{display:inline-block;font-size:12px;font-weight:600;color:#8fbaf2;background:#1d2a40;border-radius:99px;padding:2px 9px;margin-right:6px}
input[type=text],input[type=password],select{background:#17181a;border:1.5px solid var(--line);border-radius:10px;color:var(--ink);font-size:16px;padding:10px 14px}
#q{flex:1;min-width:240px;font-size:18px;padding:12px 16px}
input:focus,select:focus{outline:none;border-color:var(--blue)}
button{background:var(--blue);color:#fff;border:0;border-radius:10px;font-size:15px;font-weight:600;padding:10px 18px;cursor:pointer}
button.ghost{background:transparent;border:1.5px solid #4a4c52;color:var(--ink)}
.note{color:var(--muted);font-size:14px;margin:10px 0 0}.err{color:var(--red);font-size:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:16px;margin-top:16px}
.card{background:var(--panel);border:1.5px solid var(--line);border-radius:14px;padding:12px;cursor:pointer;display:flex;flex-direction:column;gap:6px}
.card:hover{border-color:#4a4c52}
.card img,.photo img{width:100%;object-fit:contain;background:#2a2b2e;border-radius:10px}
.card img{height:150px}
.t{font-weight:700;font-size:15px;line-height:1.3}.m{color:var(--muted);font-size:13px}
.why{font-size:12px;color:#b9c7da;line-height:1.4}
.badge{align-self:flex-start;font-size:12px;font-weight:600;padding:3px 10px;border-radius:99px}
.b3,.b2{color:var(--green);background:var(--greenbg)}.b1,.b0{color:var(--amber);background:var(--amberbg)}
.sel{display:flex;gap:28px;background:var(--panel);border:1.5px solid var(--line);border-radius:18px;padding:22px;margin-top:22px;flex-wrap:wrap}
.photo{width:300px;max-width:100%;flex:none}.photo img{height:300px}
.info{flex:1;min-width:260px}.info h2{margin:4px 0 10px;font-size:26px}
.facts{display:grid;grid-template-columns:110px 1fr;gap:6px 12px;font-size:15px}.facts .k{color:var(--muted)}
.desc{color:#c9c9c4;font-size:15px;line-height:1.5;margin:12px 0}
a.btn{display:inline-block;border:1.5px solid #4a4c52;color:var(--ink);text-decoration:none;border-radius:10px;padding:9px 16px;font-size:14px}
.actions{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.row{display:flex;justify-content:space-between;align-items:center;margin-top:26px;gap:12px;flex-wrap:wrap}
.row h3{margin:0;font-size:20px}
.seg{display:flex;border:1.5px solid var(--line);border-radius:10px;overflow:hidden;flex-wrap:wrap}
.seg button{background:transparent;color:var(--muted);border-radius:0;padding:8px 14px;font-weight:500}
.seg button.on{background:#2a2c31;color:var(--ink);font-weight:700}
.box{background:var(--panel);border:1.5px solid var(--line);border-radius:14px;padding:18px;margin-top:18px}
.login{max-width:380px;display:flex;flex-direction:column;gap:10px}
.hist{list-style:none;padding:0;margin:8px 0 0}.hist li{padding:8px 0;border-bottom:1px solid var(--line);font-size:14px;cursor:pointer}
.hist .when{color:var(--muted);font-size:12px;margin-left:8px}
.match{border-color:var(--green)}
.ai{display:inline-block;font-size:11px;font-weight:700;color:#d9b8ff;background:#2e2340;border-radius:99px;padding:1px 8px;margin-left:6px;vertical-align:middle}
.aidesc{border-left:0;background:#1f1a29;border-radius:10px;padding:10px 12px}
</style></head><body><div class="wrap">
<header><h1>Museum explorer</h1><div class="acct" id="acct"></div></header>
<nav><button id="t-explore" onclick="tab('explore')">Explore</button><button id="t-foryou" onclick="tab('foryou')">Recommended for you</button><button id="t-history" onclick="tab('history')">My history</button></nav>
<form class="s" id="f"><input type="text" id="q" placeholder="Search artifacts, e.g. horse, cypriot jug, iznik tile" autocomplete="off">
<select id="mode" title="How to search"><option value="words">Search by words</option><option value="meaning">Search by meaning</option></select>
<label class="f"><input type="checkbox" id="focus"> Only Cyprus &amp; Turkey</label><button>Search</button>
<button type="button" class="ghost" onclick="document.getElementById('file').click()">📷 Search by photo</button>
<input type="file" id="file" accept="image/*" hidden></form>
<p class="note">20,000 artifacts from The Met and the Cleveland Museum of Art, including every Cyprus and Turkey artifact found · AIE 491, Rafay Qureshi</p>
<div id="out"></div></div>
<script>
const out=document.getElementById('out');let current=null,method='B',me=null,hasC=false,hasD=false,fyMethod='C';
const esc=s=>(s??'').toString().replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const api=async(u,o)=>{const r=await fetch(u,o);const d=await r.json();if(!r.ok)throw d;return d};
const post=(u,b)=>api(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
const lab=(a,f)=>((a[f]==='Unknown'||a[f]==='Other'||!a[f])&&a[f+'_ai'])?`${esc(a[f+'_ai'])}<span class="ai" title="Predicted by the trained label model; the museum gave none">AI</span>`:esc(a[f]);
function matches(a,b){return ['culture','material','period'].filter(k=>a[k]===b[k]).length}
const img=c=>c.image_url?`<img src="${esc(c.image_url)}" alt="${esc(c.title)}" loading="lazy">`:'<div class="noimg">No photo available</div>';
const pills=c=>`<div>${c.focus?`<span class="pill">${esc(c.focus)}</span>`:''}<span class="m">${esc(c.museum)}</span>${c.liked?' <span title="You liked this">♥</span>':''}</div>`;
function cardHtml(c,base,extra=''){const n=base?matches(base,c):null;
 return `<div class="card ${extra}" onclick="openA(${c.index})">${img(c)}${pills(c)}
 <div class="t">${esc(c.title)}</div><div class="m">${esc(c.culture)} · ${esc(c.material)} · ${esc(c.date_label)}</div>
 ${c.why?`<div class="why">${esc(c.why)}</div>`:''}
 ${n!==null?`<span class="badge b${n}">${n} of 3 labels match</span>`:''}</div>`}
const grid=(items,base)=>`<div class="grid">${items.map(c=>cardHtml(c,base)).join('')}</div>`;
function tab(t){for(const x of ['explore','foryou','history'])document.getElementById('t-'+x).classList.toggle('on',x===t);
 if(t==='foryou')forYou();else if(t==='history')history_();else out.innerHTML='<p class="note">Search for something, or try a photo.</p>'}
// ---------------------------------------------------------------- account
async function refreshMe(){const d=await api('/api/me');me=d.user;hasC=d.method_c;hasD=d.method_d;
 if(!hasC){document.querySelector('#mode option[value=meaning]').disabled=true}
 document.getElementById('acct').innerHTML=me?`Signed in as <b>${esc(me)}</b> <button class="ghost" onclick="logout()">Log out</button>`
  :`<button class="ghost" onclick="showLogin()">Log in / Sign up</button>`}
function showLogin(msg=''){out.innerHTML=`<div class="box login"><h3 style="margin:0">Log in or create an account</h3>
 <p class="note" style="margin:0">${esc(msg)||'An account saves your views, likes and searches so we can recommend artifacts for you.'}</p>
 <input type="text" id="u" placeholder="Username" autocomplete="username"><input type="password" id="p" placeholder="Password (6+ characters)" autocomplete="current-password">
 <div class="actions"><button onclick="auth('login')">Log in</button><button class="ghost" onclick="auth('signup')">Create account</button></div><div class="err" id="aerr"></div></div>`}
async function auth(kind){try{await post('/api/'+kind,{username:document.getElementById('u').value,password:document.getElementById('p').value});
 await refreshMe();tab('foryou')}catch(e){document.getElementById('aerr').textContent=e.error||'Something went wrong'}}
async function logout(){await post('/api/logout',{});await refreshMe();tab('explore')}
// ---------------------------------------------------------------- search
document.getElementById('f').onsubmit=async e=>{e.preventDefault();tab('explore');
 const q=document.getElementById('q').value.trim();if(!q)return;
 const f=document.getElementById('focus').checked?'&focus=1':'';const m=document.getElementById('mode').value;
 out.innerHTML='<p class="note">Searching...</p>';
 const r=await api('/api/search?q='+encodeURIComponent(q)+f+'&mode='+m);
 out.innerHTML=r.length?`<p class="note">${m==='meaning'?'Search by meaning (Method C: MiniLM + CLIP)':'Search by words (TF-IDF)'}</p>`+grid(r):'<p class="note">No matches. Try another word, or search by meaning.</p>'};
document.getElementById('file').onchange=async e=>{const file=e.target.files[0];if(!file)return;tab('explore');
 out.innerHTML='<p class="note">Looking at your photo... (the first photo takes a few seconds while the model loads)</p>';
 try{const d=await api('/api/photo',{method:'POST',body:file});e.target.value='';
  const you=`<div class="box" style="display:flex;gap:18px;align-items:center;flex-wrap:wrap"><img src="${URL.createObjectURL(file)}" style="height:120px;border-radius:10px">
  <div>${d.match?`<h3 style="margin:0;color:var(--green)">✓ This artifact is in our collection</h3>`:`<h3 style="margin:0;color:var(--amber)">Not found in our collection</h3>`}
  <p class="note">Best photo similarity ${d.best} (we say "in the collection" from ${d.threshold})</p></div></div>`;
  out.innerHTML=you+(d.match?`<div class="row"><h3>Your artifact</h3></div><div class="grid">${cardHtml(d.match,null,'match')}</div><div class="row"><h3>Similar artifacts (Method C)</h3></div>`
   :`<div class="row"><h3>The most similar artifacts we have</h3></div>`)+grid(d.items)}
 catch(err){out.innerHTML=`<p class="err">${esc(err.error||'Upload failed')}</p>`}};
// ---------------------------------------------------------------- artifact page
async function openA(i){current=i;const d=await api(`/api/artifact?i=${i}&method=${method}`);const a=d.artifact;method=d.method;
 out.innerHTML=`<div class="sel"><div class="photo">${img(a)}</div>
 <div class="info"><div class="m">Selected artifact</div>${pills(a)}<h2>${esc(a.title)}</h2>
 <div class="facts"><div class="k">Culture</div><div>${lab(a,'culture')}</div><div class="k">Material</div><div>${lab(a,'material')}</div>
 <div class="k">Date</div><div>${esc(a.date_label)}</div><div class="k">Period</div><div>${esc(a.period)}</div>
 <div class="k">Gallery</div><div>${a.gallery?esc(a.gallery):'Not on display'}</div></div>
 ${a.description?`<p class="desc">${esc(a.description)}</p>`:a.ai_description?`<p class="desc aidesc"><span class="ai">AI-generated description</span><br>${esc(a.ai_description)}<br><span class="m">Written by a vision-language model from the photo and the museum's labels. Not from the museum.</span></p>`:'<p class="desc"><i>This museum gives no written description for this artifact.</i></p>'}
 <div class="actions"><button id="like" onclick="like(${i},${!a.liked})">${a.liked?'♥ Liked':'♡ Like'}</button>
 <a class="btn" href="${esc(a.museum_url)}" target="_blank" rel="noopener">↗ View on ${esc(a.museum)} website</a></div></div></div>
 <div class="row"><h3>Top 5 similar artifacts</h3><div class="seg">
 ${hasC?`<button class="${method==='C'?'on':''}" onclick="setM('C')">Deep learning (Method C)</button>`:''}
 ${hasD?`<button class="${method==='D'?'on':''}" onclick="setM('D')">+ AI descriptions (Method D)</button>`:''}
 <button class="${method==='B'?'on':''}" onclick="setM('B')">Text + labels (Method B)</button>
 <button class="${method==='A'?'on':''}" onclick="setM('A')">Text only (Method A)</button></div></div>
 ${grid(d.similar,a)}`;window.scrollTo(0,0)}
function setM(m){method=m;openA(current)}
async function like(i,on){if(!me)return showLogin('Log in to like artifacts.');await post('/api/like',{i,like:on});openA(i)}
// ---------------------------------------------------------------- for you + history
async function forYou(){if(!me)return showLogin('Log in to get recommendations made for you.');
 const d=await api('/api/foryou?method='+fyMethod);
 if(!d.based_on){out.innerHTML='<div class="box"><h3 style="margin-top:0">Recommended for you</h3><p class="note">Open or like a few artifacts first. We learn what you are interested in from them.</p></div>';return}
 out.innerHTML=`<div class="row"><h3>Recommended for you</h3><div class="seg">
 ${hasC?`<button class="${d.method==='C'?'on':''}" onclick="fyMethod='C';forYou()">Deep learning (C)</button>`:''}
 <button class="${d.method==='B'?'on':''}" onclick="fyMethod='B';forYou()">Text + labels (B)</button></div></div>
 <p class="note">Based on ${d.based_on} artifacts you viewed or liked (${d.likes} liked; a like counts 3 times as much as a view, newer actions count more).</p>
 ${grid(d.items)}
 ${d.galleries.length?`<div class="box"><h3 style="margin-top:0">Galleries to visit</h3>${d.galleries.map(g=>`<div>${esc(g.gallery)} <span class="m">· ${g.count} artifacts you may like</span></div>`).join('')}</div>`:''}`}
async function history_(){if(!me)return showLogin('Log in to see your history.');const d=await api('/api/history');
 const when=t=>new Date(t*1000).toLocaleString();
 out.innerHTML=`<div class="row"><h3>Liked (${d.likes.length})</h3></div>${d.likes.length?grid(d.likes):'<p class="note">Nothing liked yet.</p>'}
 <div class="box"><h3 style="margin-top:0">Recent activity</h3><ul class="hist">${d.events.map(e=>e.action==='view'
  ?`<li onclick="openA(${e.artifact.index})">👁 Viewed <b>${esc(e.artifact.title)}</b><span class="when">${when(e.ts)}</span></li>`
  :`<li>🔎 Searched “${esc(e.query)}”${e.artifact?` → <b>${esc(e.artifact.title)}</b>`:''}<span class="when">${when(e.ts)}</span></li>`).join('')||'<li>No activity yet.</li>'}</ul></div>`}
refreshMe().then(()=>tab('explore'));
</script></body></html>"""


if __name__ == "__main__":
    init_db()
    print(f"Museum explorer running. Open http://localhost:{PORT} in your browser. Stop with Ctrl + C.")
    print("Method C (deep learning):", "ON" if rec.has_deep else "OFF (run backend/ai_models/build_embeddings.py first)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
