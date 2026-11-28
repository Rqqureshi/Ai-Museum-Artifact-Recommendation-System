import { useEffect, useState } from "react";
import { Clock, Heart, Search, Trash2 } from "lucide-react";
import { Link } from "react-router-dom";
import { api } from "../lib/api.js";
import { useAuth } from "../lib/auth.jsx";
import { ArtifactRow, Grid, SkeletonGrid } from "../components/ui.jsx";

export function SignInWall({ icon: Icon, title, text }) {
  const { requireLogin } = useAuth();
  return (
    <div className="empty">
      <Icon size={56} strokeWidth={1.2} />
      <h2>{title}</h2>
      <p className="muted">{text}</p>
      <button className="primary-btn" onClick={() => requireLogin(text)}>Sign in</button>
    </div>
  );
}

function dayLabel(ts) {
  const d = new Date(ts * 1000), today = new Date();
  const diff = Math.round((new Date(today.toDateString()) - new Date(d.toDateString())) / 864e5);
  if (diff === 0) return "Today";
  if (diff === 1) return "Yesterday";
  return d.toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long" });
}

export function HistoryPage() {
  const { user } = useAuth();
  const [items, setItems] = useState(null);
  useEffect(() => { if (user) api.history().then((d) => setItems(d.items)); }, [user]);
  if (user === null) return <SignInWall icon={Clock} title="Keep track of what you explore" text="Your history is saved only when you are signed in." />;
  if (!items) return <div className="page narrow"><SkeletonGrid n={6} /></div>;

  const groups = [];
  for (const e of items) {
    const label = dayLabel(e.ts);
    if (!groups.length || groups.at(-1).label !== label) groups.push({ label, items: [] });
    groups.at(-1).items.push(e);
  }
  const clear = async () => { if (confirm("Clear all your history?")) { await api.clearHistory(); setItems([]); } };
  return (
    <div className="page narrow">
      <div className="page-head">
        <h1>History</h1>
        {items.length > 0 && <button className="pill-btn" onClick={clear}><Trash2 size={18} /> Clear all history</button>}
      </div>
      {!items.length && <div className="empty"><p className="muted">No history yet. <Link to="/">Start exploring</Link>.</p></div>}
      {groups.map((g) => (
        <section key={g.label}>
          <h2 className="section-title">{g.label}</h2>
          <div className="rows">
            {g.items.map((e, k) => e.action === "view" && e.artifact ? (
              <ArtifactRow key={k} a={e.artifact} extra={<div className="faint small">Viewed {new Date(e.ts * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</div>} />
            ) : (
              <Link key={k} className="search-hist" to={e.query === "photo search" ? (e.artifact ? `/artifact/${e.artifact.index}` : "/") : `/search?q=${encodeURIComponent(e.query || "")}`}>
                <Search size={18} /> {e.query === "photo search" ? "Searched by photo" : <>Searched “{e.query}”</>}
                <span className="faint small">{new Date(e.ts * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
              </Link>
            ))}
          </div>
        </section>
      ))}
    </div>
  );
}

export function LikedPage() {
  const { user } = useAuth();
  const [items, setItems] = useState(null);
  useEffect(() => { if (user) api.likes().then((d) => setItems(d.items)); }, [user]);
  if (user === null) return <SignInWall icon={Heart} title="Save the artifacts you love" text="Sign in to like artifacts. Likes count three times as much as views in your recommendations." />;
  return (
    <div className="page">
      <div className="page-head"><h1>Liked artifacts</h1>{items && <span className="muted">{items.length} artifacts</span>}</div>
      {!items ? <SkeletonGrid /> : items.length ? <Grid items={items} /> : <div className="empty"><p className="muted">Nothing liked yet. Tap the heart on any artifact.</p></div>}
    </div>
  );
}
