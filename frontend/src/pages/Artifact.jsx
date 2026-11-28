import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Check, ExternalLink, Heart, Link2, Loader2, MapPin, Sparkles, User, X } from "lucide-react";
import { api } from "../lib/api.js";
import { useAuth } from "../lib/auth.jsx";
import { AiBadge, Thumb } from "../components/ui.jsx";

function Fact({ label, value, ai }) {
  if (!value || value === "Unknown" || value === "Other") return null;
  return (<><dt>{label}</dt><dd>{value} {ai && <AiBadge title="Predicted by our trained model; the museum did not record it" />}</dd></>);
}

function SimilarCard({ a }) {
  const level = a.matches >= 2 ? "good" : a.matches === 1 ? "some" : "none";
  return (
    <Link to={`/artifact/${a.index}`} className="similar">
      <span className="rank">#{a.rank}</span>
      <div className="frame"><Thumb src={a.image} alt={a.title} /></div>
      <div className="label">
        <h3 className="card-title">{a.title}</h3>
        <div className="card-meta">{[a.culture !== "Unknown" ? a.culture : null, a.material !== "Other" ? a.material : null, a.date_label].filter(Boolean).join(" · ")}</div>
        <span className={`match ${level}`}>{a.matches} of 3 labels match</span>
      </div>
    </Link>
  );
}

export default function ArtifactPage() {
  const { id } = useParams();
  const { user, requireLogin } = useAuth();
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [zoom, setZoom] = useState(false);
  const [copied, setCopied] = useState(false);
  const [more, setMore] = useState(false);

  useEffect(() => {
    setData(null); setError(null); setMore(false);
    api.artifact(id).then(setData).catch((e) => setError(e.status === 404 ? "This artifact does not exist." : e.message));
  }, [id, user]);

  // A new contribution without a description: the AI is writing one; check again every 5 seconds.
  useEffect(() => {
    if (!data?.artifact.ai_pending) return undefined;
    const t = setTimeout(() => api.artifact(id).then(setData).catch(() => {}), 5000);
    return () => clearTimeout(t);
  }, [data, id]);

  if (error) return <div className="empty"><h2>{error}</h2><Link to="/">Back to Explore</Link></div>;
  if (!data) return (
    <div className="page"><div className="object skeleton"><div className="object-photo"><div className="thumb" /></div>
      <div className="object-info"><div className="sk-line" /><div className="sk-line short" /><div className="sk-line" /></div></div></div>
  );

  const a = data.artifact;
  const like = async () => {
    if (!user) return requireLogin("Sign in to like artifacts and get recommendations.");
    const r = await api.like(a.index, !a.liked);
    setData({ ...data, artifact: { ...a, liked: r.liked, likes: r.likes } });
  };
  const share = async () => {
    try { await navigator.clipboard.writeText(window.location.href); setCopied(true); setTimeout(() => setCopied(false), 1800); } catch { /* ignore */ }
  };
  const text = a.description || a.ai_description || "";
  const long = text.length > 520;

  return (
    <div className="page">
      <article className="object">
        <button className="object-photo" onClick={() => a.image && setZoom(true)} aria-label="Enlarge photo">
          <Thumb src={a.image} alt={a.title} />
        </button>
        <div className="object-info">
          <div className="eyebrow">
            {a.contributor ? <><User size={14} /> Contributed by {a.contributor} · verified by AI</> : a.museum}
            {a.focus && <span className="tag inline">{a.focus === "Turkey" ? "Türkiye" : a.focus}</span>}
          </div>
          <h1 className="object-title">{a.title}</h1>
          <dl className="facts">
            <Fact label="Culture" value={a.culture} ai={a.culture_is_ai} />
            <Fact label="Material" value={a.material} ai={a.material_is_ai} />
            <Fact label="Date" value={a.date_label} />
            <Fact label="Period" value={a.period} />
            <Fact label="Type" value={a.type} />
            <Fact label="Department" value={a.department} />
          </dl>
          {a.description ? (
            <p className={`desc ${long && !more ? "clamp" : ""}`}>{a.description}</p>
          ) : a.ai_description ? (
            <div className="ai-desc">
              <div className="ai-desc-head"><Sparkles size={14} /> AI-generated description</div>
              <p className={long && !more ? "clamp" : ""}>{a.ai_description}</p>
              <div className="faint small">Written by a vision-language model (Qwen3-VL) from the photo and the {a.museum === "Community contribution" ? "contributor's" : "museum's"} labels. {a.museum === "Community contribution" ? "Not from the official source" : "Not from the museum"}; it may contain mistakes.</div>
            </div>
          ) : a.ai_pending ? (
            <div className="ai-desc">
              <div className="ai-desc-head"><Loader2 size={14} className="spin" /> The AI is writing a description from the photo…</div>
              <div className="faint small">This takes about half a minute. It will be marked as AI-generated.</div>
            </div>
          ) : <p className="desc faint">{a.contributor !== undefined && a.museum === "Community contribution" ? "No description yet." : "The museum gives no written description for this artifact."}</p>}
          {long && <button className="link-btn" onClick={() => setMore(!more)}>{more ? "Show less" : "Read more"}</button>}
          {a.gallery && <div className="note"><MapPin size={16} /> On display: {a.gallery}</div>}
          <div className="actions">
            <button className={`outline-btn ${a.liked ? "liked" : ""}`} onClick={like} aria-pressed={a.liked}>
              <Heart size={18} fill={a.liked ? "currentColor" : "none"} /> {a.liked ? "Liked" : "Like"} · {a.likes}
            </button>
            {a.museum_url && (
              <a className="primary-btn" href={a.museum_url} target="_blank" rel="noopener noreferrer"><ExternalLink size={17} /> View official source</a>
            )}
            <button className="outline-btn" onClick={share}>{copied ? <Check size={17} /> : <Link2 size={17} />} {copied ? "Link copied" : "Share"}</button>
          </div>
          {a.licence && <div className="tiny left">{a.licence}</div>}
        </div>
      </article>

      <section>
        <div className="section-head">
          <h2 className="section-title">Top 5 similar artifacts</h2>
          <span className="faint small">Ranked by our deep-learning recommender (text meaning + photo)</span>
        </div>
        <div className="top5">{data.related.map((r) => <SimilarCard key={r.index} a={r} />)}</div>
      </section>

      {zoom && (
        <div className="lightbox" onClick={() => setZoom(false)}>
          <button className="icon-btn modal-x light" aria-label="Close"><X size={24} /></button>
          <img src={a.image} alt={a.title} />
        </div>
      )}
    </div>
  );
}
