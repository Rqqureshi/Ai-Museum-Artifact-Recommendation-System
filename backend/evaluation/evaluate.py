"""
Evaluation - which method gives the best recommendations: A, B or C?

How it works (blind test, so nobody favours a method by accident):
    1. 30 test artifacts are picked with a fixed seed: 10 Cyprus, 10 Turkey, 10 other countries,
       half WITH a description and half WITHOUT (where the methods should differ most).
    2. For each, methods A, B and C each give their top 5. The 15 results are MIXED together,
       duplicates shown once, and the method names are HIDDEN.
    3. You tick the ones that are relevant, using the rule shown on the page.
    4. The script then calculates Precision@5 for each method (overall and per group),
       the metadata match rate and the response time.

Run:
    python backend/evaluation/evaluate.py            -> opens the judging page on http://localhost:8001
    python backend/evaluation/evaluate.py --report   -> prints and saves the results (after judging)
"""
import json
import math
import random
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from recommender import DATA, META, Recommender

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
TESTSET = RESULTS / "eval_testset.json"
JUDGED = RESULTS / "eval_judgments.csv"
METHODS = ["A", "B", "C", "D"]   # D = B + AI-generated descriptions (dataset v3)
SEED = 42
PORT = 8001
RULE = ("Tick a result if a museum visitor who is interested in the selected artifact would ALSO want to see it: "
        "the same kind of object, OR the same culture and period, OR a clearly similar style, decoration or subject.")


def clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or v == "none":
        return None
    return v.item() if hasattr(v, "item") else v


def build_testset(rec: Recommender) -> list:
    """Pick 30 test artifacts (fixed seed) and store every method's top 5."""
    if TESTSET.exists():
        return json.loads(TESTSET.read_text())
    df, rng = rec.df, random.Random(SEED)
    photo = df["image_url"].notna() & (df["image_url"] != "none")
    if rec.has_deep:
        photo &= rec.has_image
    picks = []
    for focus in ["Cyprus", "Turkey", ""]:
        group = df[photo & (df["focus"].fillna("") == focus)]
        with_d = list(group.index[group["description"].notna()])
        without = list(group.index[group["description"].isna()])
        n_with = min(5, len(with_d))
        picks += rng.sample(with_d, n_with) + rng.sample(without, 10 - n_with)
    tests = []
    for i in picks:
        tests.append({"query": int(i),
                      "group": df.at[i, "focus"] if isinstance(df.at[i, "focus"], str) else "Other",
                      "has_description": bool(pd.notna(df.at[i, "description"])),
                      "top5": {m: [j for j, _ in rec.similar(i, m)] for m in METHODS}})
    RESULTS.mkdir(exist_ok=True)
    TESTSET.write_text(json.dumps(tests))
    return tests


def load_judged() -> dict:
    if not JUDGED.exists():
        return {}
    j = pd.read_csv(JUDGED)
    return {(int(q), int(c)): int(r) for q, c, r in zip(j["query"], j["candidate"], j["relevant"])}


def report(rec: Recommender, tests: list) -> None:
    judged = load_judged()
    rows = []
    for t in tests:
        q = t["query"]
        for m in METHODS:
            top = t["top5"][m]
            if not all((q, c) in judged for c in top):
                continue
            rel = [judged[(q, c)] for c in top]
            labels = sum(rec.df.at[c, f] == rec.df.at[q, f] for c in top for f in META) / (len(top) * len(META))
            rows.append({"query": q, "method": m, "group": t["group"],
                         "description": "with description" if t["has_description"] else "no description",
                         "precision_at_5": sum(rel) / 5, "metadata_match": labels})
    if not rows:
        print("No judgments yet. Run: python backend/evaluation/evaluate.py")
        return
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "eval_per_query.csv", index=False)

    # response time: average over the 30 test artifacts
    speed = {}
    for m in METHODS:
        start = time.perf_counter()
        for t in tests:
            rec.similar(t["query"], m)
        speed[m] = (time.perf_counter() - start) / len(tests) * 1000

    overall = res.groupby("method")[["precision_at_5", "metadata_match"]].mean()
    overall["ms_per_query"] = pd.Series(speed)
    by_desc = res.pivot_table(index="description", columns="method", values="precision_at_5")
    by_group = res.pivot_table(index="group", columns="method", values="precision_at_5")
    n_done = res["query"].nunique()

    lines = [f"EVALUATION - {n_done} of {len(tests)} test artifacts judged", "",
             "Overall (higher is better, except time):", overall.round(3).to_string(), "",
             "Precision@5 by description:", by_desc.round(3).to_string(), "",
             "Precision@5 by region:", by_group.round(3).to_string()]
    text = "\n".join(lines)
    (RESULTS / "evaluation.txt").write_text(text, encoding="utf-8")
    print(text)

    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=200)
    groups = list(by_desc.index) + ["overall"]
    vals = {m: list(by_desc[m]) + [overall.at[m, "precision_at_5"]] for m in METHODS}
    colors = {"A": "#9AA6BA", "B": "#2a78d6", "C": "#eb6834", "D": "#3a9a6a"}
    names = {"A": "A: text only", "B": "B: text + labels", "C": "C: deep learning", "D": "D: B + AI text"}
    w = 0.2
    for k, m in enumerate(METHODS):
        xs = [x + (k - 1.5) * w for x in range(len(groups))]
        bars = ax.bar(xs, vals[m], width=w - 0.02, color=colors[m], label=names[m])
        for b, v in zip(bars, vals[m]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7, color="#52514e")
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Precision@5")
    ax.set_title("Precision@5 by method", loc="left", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    fig.tight_layout()
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "figures" / "evaluation.png")
    print(f"\nSaved: results/evaluation.txt, results/eval_per_query.csv, results/figures/evaluation.png")


# ---------------------------------------------------------------- judging page
def serve(rec: Recommender, tests: list) -> None:
    def card(i):
        r = rec.df.loc[i]
        return {k: clean(r[k]) for k in ["title", "culture", "material", "date_label", "image_url", "description", "museum"]} | {"index": int(i)}

    class Handler(BaseHTTPRequestHandler):
        def send(self, body, ctype="application/json"):
            data = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                return self.send(PAGE.replace("__RULE__", RULE), "text/html")
            if path == "/api/next":
                judged = load_judged()
                for n, t in enumerate(tests):
                    pool = sorted({c for m in METHODS for c in t["top5"][m]})
                    if not all((t["query"], c) in judged for c in pool):
                        random.Random(t["query"]).shuffle(pool)   # mixed order, no method names
                        return self.send(json.dumps({"n": n + 1, "total": len(tests), "query": card(t["query"]),
                                                     "candidates": [card(c) for c in pool]}))
                return self.send(json.dumps({"done": True}))
            self.send("{}")

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            rows = pd.DataFrame([{"query": data["query"], "candidate": c, "relevant": int(c in data["relevant"])}
                                 for c in data["all"]])
            rows.to_csv(JUDGED, mode="a", header=not JUDGED.exists(), index=False)
            self.send("{}")

        def log_message(self, *a):
            pass

    print(f"Judging page: open http://localhost:{PORT}  (stop with Ctrl + C; your ticks are saved after each artifact)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Blind evaluation</title>
<style>body{margin:0;background:#121315;color:#f1f0ec;font-family:system-ui,Segoe UI,Arial,sans-serif}
.wrap{max-width:1200px;margin:0 auto;padding:24px}.rule{background:#1d2a40;color:#cfe0f7;border-radius:12px;padding:14px 18px;font-size:15px;line-height:1.5}
.q{display:flex;gap:22px;background:#1b1c1f;border:1.5px solid #2c2e33;border-radius:16px;padding:18px;margin:18px 0}
.q img{width:220px;height:220px;object-fit:contain;background:#2a2b2e;border-radius:10px}.q h2{margin:4px 0 8px}
.m{color:#a3a5ab;font-size:14px}.d{color:#c9c9c4;font-size:14px;line-height:1.5;max-height:110px;overflow:auto}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:14px}
.c{background:#1b1c1f;border:2px solid #2c2e33;border-radius:12px;padding:10px;cursor:pointer;user-select:none}
.c.on{border-color:#3fb96a;background:#16301f}.c img{width:100%;height:140px;object-fit:contain;background:#2a2b2e;border-radius:8px}
.t{font-weight:700;font-size:14px;margin-top:6px}.bar{display:flex;justify-content:space-between;align-items:center;margin-top:18px}
button{background:#2f7be0;color:#fff;border:0;border-radius:10px;font-size:16px;font-weight:600;padding:12px 24px;cursor:pointer}</style></head>
<body><div class="wrap"><h1>Blind evaluation</h1><div class="rule"><b>Rule:</b> __RULE__<br>Click a card to mark it relevant (green). The method names are hidden.</div><div id="out"></div></div>
<script>
const esc=s=>(s??'').toString().replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const img=c=>c.image_url?`<img src="${esc(c.image_url)}" alt="">`:'<div class="m">No photo</div>';
let cur=null,sel=new Set();
async function next(){const d=await (await fetch('/api/next')).json();const out=document.getElementById('out');
 if(d.done){out.innerHTML='<h2>All done! Now run: python src\\evaluate.py --report</h2>';return}
 cur=d;sel=new Set();const q=d.query;
 out.innerHTML=`<div class="bar"><b>Artifact ${d.n} of ${d.total}</b></div>
 <div class="q">${img(q)}<div><div class="m">Selected artifact · ${esc(q.museum)}</div><h2>${esc(q.title)}</h2>
 <div class="m">${esc(q.culture)} · ${esc(q.material)} · ${esc(q.date_label)}</div><p class="d">${esc(q.description||'(no description)')}</p></div></div>
 <div class="grid">${d.candidates.map(c=>`<div class="c" data-i="${c.index}">${img(c)}<div class="t">${esc(c.title)}</div>
 <div class="m">${esc(c.culture)} · ${esc(c.material)} · ${esc(c.date_label)}</div></div>`).join('')}</div>
 <div class="bar"><span class="m">Tick every relevant one, then save.</span><button id="save">Save and next →</button></div>`;
 document.querySelectorAll('.c').forEach(el=>el.onclick=()=>{const i=+el.dataset.i;sel.has(i)?sel.delete(i):sel.add(i);el.classList.toggle('on')});
 document.getElementById('save').onclick=async()=>{await fetch('/api/judge',{method:'POST',body:JSON.stringify({query:cur.query.index,
  all:cur.candidates.map(c=>c.index),relevant:[...sel]})});window.scrollTo(0,0);next()}}
next();
</script></body></html>"""


def main():
    rec = Recommender(pd.read_csv(DATA))
    if not rec.has_deep:
        print("Method C is not ready yet. Run build_embeddings.py first.")
        return
    tests = build_testset(rec)
    if "--report" in sys.argv:
        report(rec, tests)
    else:
        serve(rec, tests)


if __name__ == "__main__":
    main()
