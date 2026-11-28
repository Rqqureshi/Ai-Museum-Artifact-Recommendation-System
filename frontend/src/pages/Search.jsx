import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Sparkles } from "lucide-react";
import { api } from "../lib/api.js";
import { ArtifactRow } from "../components/ui.jsx";

export default function SearchPage() {
  const [params, setParams] = useSearchParams();
  const q = params.get("q") || "";
  const mode = params.get("mode") || "words";
  const focus = params.get("focus") || "";
  const [items, setItems] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!q) return;
    setItems(null); setError(null);
    api.search(q, mode, focus).then((d) => setItems(d.items)).catch((e) => setError(e.message));
  }, [q, mode, focus]);

  const set = (k, v) => { const p = Object.fromEntries(params); if (v) p[k] = v; else delete p[k]; setParams(p); };

  return (
    <div className="page narrow">
      <div className="search-head">
        <div className="chips">
          {[["", "All countries"], ["Turkey", "Türkiye"], ["Cyprus", "Cyprus"]].map(([v, l]) => (
            <button key={l} className={`chip ${focus === v ? "on" : ""}`} onClick={() => set("focus", v)}>{l}</button>
          ))}
          <span className="chip-gap" />
          <button className={`chip ${mode === "words" ? "on" : ""}`} onClick={() => set("mode", "words")}>Exact words</button>
          <button className={`chip ${mode === "meaning" ? "on" : ""}`} onClick={() => set("mode", "meaning")}><Sparkles size={14} /> By meaning</button>
        </div>
        {items && <p className="muted">{items.length ? `${items.length} results for “${q}”` : ""}{mode === "meaning" ? " · AI search reads the meaning of your words and looks at the photos" : ""}</p>}
      </div>
      {error && <div className="error">{error}</div>}
      {!items && !error && <div className="rows">{Array.from({ length: 6 }, (_, k) => <div key={k} className="row skeleton"><div className="row-thumb" /><div className="row-body"><div className="sk-line" /><div className="sk-line short" /></div></div>)}</div>}
      {items && !items.length && (
        <div className="empty"><h3>No results for “{q}”</h3>
          {mode === "words" && <p>Try <button className="link-btn" onClick={() => set("mode", "meaning")}>searching by meaning</button>: it also finds artifacts described with other words.</p>}
        </div>
      )}
      {items && <div className="rows">{items.map((a) => <ArtifactRow key={a.index} a={a} />)}</div>}
    </div>
  );
}
