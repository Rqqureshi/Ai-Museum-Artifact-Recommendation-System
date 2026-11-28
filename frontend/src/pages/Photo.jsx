import { useEffect, useState } from "react";
import { Link, Navigate, useLocation } from "react-router-dom";
import { CheckCircle2, SearchX } from "lucide-react";
import { api } from "../lib/api.js";
import { Grid, SkeletonGrid, Thumb } from "../components/ui.jsx";
import { useAuth } from "../lib/auth.jsx";

export default function PhotoPage() {
  const { state } = useLocation();
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const { stats } = useAuth();

  useEffect(() => {
    if (!state?.image) return;
    setResult(null); setError(null);
    api.photo(state.image).then(setResult).catch((e) => setError(e.message));
  }, [state]);

  if (!state?.image) return <Navigate to="/" replace />;
  return (
    <div className="page">
      <div className="photo-head">
        <img src={state.image} alt="Your photo" className="your-photo" />
        <div>
          {!result && !error && <><h2>Looking at your photo…</h2><p className="muted">DINOv2 compares it with {stats.with_photo ? stats.with_photo.toLocaleString("en-US") : "all"} artifact photos.</p></>}
          {error && <div className="error">{error}</div>}
          {result?.found && (
            <>
              <h2 className="ok"><CheckCircle2 /> This artifact is in our collection</h2>
              <p className="muted">Our trained verifier is {Math.round(result.confidence * 100)}% sure (90.8% accurate on held-out tests).</p>
              <Link to={`/artifact/${result.match.index}`} className="match-card">
                <Thumb src={result.match.image} alt={result.match.title} />
                <div><strong>{result.match.title}</strong><div className="faint">{result.match.museum} · {result.match.date_label}</div></div>
              </Link>
            </>
          )}
          {result && !result.found && (
            <>
              <h2 className="warn"><SearchX /> Not found in our collection</h2>
              <p className="muted">These are the most similar artifacts we have. Is it a real museum object? You can <Link to="/contribute">contribute it</Link>.</p>
            </>
          )}
        </div>
      </div>
      <h2 className="section-title">{result?.found ? "More like it" : "Most similar artifacts"}</h2>
      {result ? <Grid items={result.items} /> : !error && <SkeletonGrid n={8} />}
    </div>
  );
}
