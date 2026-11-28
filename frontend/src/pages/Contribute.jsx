import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { AlertTriangle, CheckCircle2, ImagePlus, Loader2, ShieldCheck, Upload, XCircle } from "lucide-react";
import { api, fileToDataUrl } from "../lib/api.js";
import { useAuth } from "../lib/auth.jsx";
import { Thumb } from "../components/ui.jsx";
import { SignInWall } from "./Library.jsx";

const STEPS = ["Required details", "Official source", "Source matches", "Photo shows an artifact",
  "Not already in the collection", "Details fit the photo"];
const EMPTY = { title: "", culture: "", material: "", type: "", date_label: "", year: "", description: "", source_url: "", show_name: true };

function StatusIcon({ s }) {
  if (s === "pass") return <CheckCircle2 className="ok" size={20} />;
  if (s === "warn") return <AlertTriangle className="warn" size={20} />;
  if (s === "fail") return <XCircle className="bad" size={20} />;
  return <Loader2 className="spin" size={20} />;
}

export default function ContributePage() {
  const { user, refresh, profile, editName } = useAuth();
  const [form, setForm] = useState(EMPTY);
  const [image, setImage] = useState(null);
  const [drag, setDrag] = useState(false);
  const [busy, setBusy] = useState(false);
  const [step, setStep] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [mine, setMine] = useState([]);
  const fileRef = useRef(null);

  const loadMine = () => api.contributions().then((d) => setMine(d.items)).catch(() => {});
  useEffect(() => { if (user) loadMine(); }, [user]);
  useEffect(() => {
    if (!busy) return undefined;
    const t = setInterval(() => setStep((s) => Math.min(s + 1, STEPS.length - 1)), 1400);
    return () => clearInterval(t);
  }, [busy]);

  if (user === null) return <SignInWall icon={Upload} title="Contribute an artifact" text="Sign in to add an artifact. Our AI checks every contribution before it joins the collection." />;

  const set = (k) => (e) => setForm({ ...form, [k]: e.target.type === "checkbox" ? e.target.checked : e.target.value });
  const pickFile = async (file) => {
    if (!file) return;
    try { setImage(await fileToDataUrl(file)); setError(null); } catch (e) { setError(e.message); }
  };
  const submit = async (e) => {
    e.preventDefault();
    if (!image) return setError("Please add a photo of the artifact.");
    setBusy(true); setStep(0); setResult(null); setError(null);
    try {
      const r = await api.contribute({ ...form, image });
      setResult(r);
      if (r.accepted) { setForm(EMPTY); setImage(null); refresh(); }   // the artifact count goes up
      loadMine();
    } catch (err) { setError(err.message); }
    finally { setBusy(false); }
  };

  return (
    <div className="page narrow">
      <div className="page-head"><h1>Contribute an artifact</h1></div>
      <p className="muted lead">Know a museum artifact that is missing here? Add it with a photo and a link to its <strong>official source</strong>{" "}
        (the museum's, a government's or a university's own page). Our AI checks it first; accepted artifacts appear for everyone right away.</p>

      <form className="contribute" onSubmit={submit}>
        <div
          className={`dropzone ${drag ? "drag" : ""} ${image ? "has" : ""}`}
          onClick={() => fileRef.current.click()}
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); pickFile(e.dataTransfer.files[0]); }}
          role="button" tabIndex={0} aria-label="Add a photo"
        >
          {image ? <img src={image} alt="Your artifact" /> : (<><ImagePlus size={40} strokeWidth={1.3} /><strong>Add a photo</strong><span className="faint">Drag a photo here or click to choose</span></>)}
          <input ref={fileRef} type="file" accept="image/*" hidden onChange={(e) => pickFile(e.target.files[0])} />
        </div>

        <div className="fields">
          <label className="full">Title *<input value={form.title} onChange={set("title")} placeholder="e.g. Iznik dish with tulips" required maxLength={160} /></label>
          <label>Culture / country<input value={form.culture} onChange={set("culture")} placeholder="e.g. Turkey" /></label>
          <label>Material *<input value={form.material} onChange={set("material")} placeholder="e.g. fritware, silver, wool" /></label>
          <label>Object type<input value={form.type} onChange={set("type")} placeholder="e.g. Dish, Tile, Coin" /></label>
          <label>Date *<input value={form.date_label} onChange={set("date_label")} placeholder="e.g. ca. 1575" required /></label>
          <label>Year (approx.)<input value={form.year} onChange={set("year")} placeholder="1575 (use -500 for 500 BCE)" inputMode="numeric" pattern="-?\d{1,4}" /></label>
          <label className="full">Official source link *<input type="url" value={form.source_url} onChange={set("source_url")} placeholder="https://www.museum.org/collection/object/…" required /></label>
          <label className="full">Description<textarea rows={4} value={form.description} onChange={set("description")} placeholder="What is it, what does it show? (optional)" maxLength={2000} /></label>
          <label className="check full"><input type="checkbox" checked={form.show_name} onChange={set("show_name")} />
            Show my name on the artifact as “Contributed by {profile.display_name || user}”</label>
          {form.show_name && (
            <div className="hint full">
              {profile.has_display_name ? <>This is your display name. </> : <>You have not chosen a display name yet, so a short form of your username is used. </>}
              <button type="button" className="link-btn" onClick={editName}>{profile.has_display_name ? "Change it" : "Choose a display name"}</button>
            </div>
          )}
          {error && <div className="error full">{error}</div>}
          <button className="primary-btn full" disabled={busy}>{busy ? "Checking…" : <><ShieldCheck size={18} /> Submit for AI verification</>}</button>
        </div>
      </form>

      {(busy || result) && (
        <section className={`verify ${result ? (result.accepted ? "accepted" : "rejected") : ""}`}>
          <h2>{busy ? "AI verification in progress…" : result.accepted ? "Accepted: your artifact is now in the collection" : "Not accepted"}</h2>
          <ul>
            {(result ? result.checks : STEPS.map((c, k) => ({ check: c, status: k < step ? "pass-pending" : null }))).map((c, k) => (
              <li key={c.check}>
                {result ? <StatusIcon s={c.status} /> : k < step ? <CheckCircle2 className="faint" size={20} /> : <StatusIcon s={null} />}
                <div><strong>{c.check}</strong>{result && <div className="faint small">{c.reason}</div>}
                  {c.existing !== undefined && <Link to={`/artifact/${c.existing}`} className="small">See the existing artifact</Link>}</div>
              </li>
            ))}
          </ul>
          {result?.accepted && <Link className="primary-btn" to={`/artifact/${result.artifact}`}>View your artifact</Link>}
          {result && !result.accepted && <p className="muted small">Fix the red items and submit again.</p>}
        </section>
      )}

      {mine.length > 0 && (
        <section>
          <h2 className="section-title">My contributions</h2>
          <div className="rows">
            {mine.map((c) => (
              <div key={c.id} className="contrib-row">
                {c.artifact ? <Link to={`/artifact/${c.artifact.index}`}><Thumb src={c.artifact.image} alt={c.title} /></Link> : <Thumb />}
                <div>
                  <strong>{c.title}</strong>
                  <div className={`status ${c.status}`}>{c.status === "accepted" ? "Accepted" : c.status === "rejected" ? "Not accepted" : "Pending"}</div>
                  <div className="faint small">{new Date(c.created * 1000).toLocaleString()}</div>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
