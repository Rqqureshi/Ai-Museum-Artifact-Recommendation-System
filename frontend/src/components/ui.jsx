import { useEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router-dom";
import {
  Camera, Clock, Eye, EyeOff, Heart, Landmark, LogOut, Menu, Moon, Plus, Search, Sparkles, Sun, Upload, User, X,
} from "lucide-react";
import { fileToDataUrl } from "../lib/api.js";
import { useAuth, useCount } from "../lib/auth.jsx";

// ---------------------------------------------------------------- theme
function useTheme() {
  const [theme, setTheme] = useState(() => {
    try { return localStorage.getItem("theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"); }
    catch { return "light"; }
  });
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("theme", theme); } catch { /* private mode */ }
  }, [theme]);
  return [theme, () => setTheme((t) => (t === "dark" ? "light" : "dark"))];
}

// ---------------------------------------------------------------- search box (header and home hero)
export function SearchBox({ big = false, autoFocus = false }) {
  const [params] = useSearchParams();
  const [q, setQ] = useState(params.get("q") || "");
  const [mode, setMode] = useState(params.get("mode") || "words");
  const [error, setError] = useState(null);
  const navigate = useNavigate();
  const fileRef = useRef(null);
  const count = useCount();
  useEffect(() => { setQ(params.get("q") || ""); }, [params]);

  const submit = (e) => {
    e.preventDefault();
    if (q.trim()) navigate(`/search?q=${encodeURIComponent(q.trim())}&mode=${mode}`);
  };
  const onPhoto = async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    try { navigate("/photo", { state: { image: await fileToDataUrl(file) } }); setError(null); }
    catch (err) { setError(err.message); }
  };
  return (
    <form className={`searchbox ${big ? "big" : ""}`} onSubmit={submit} role="search">
      <Search size={big ? 22 : 18} className="search-icon" />
      <input value={q} onChange={(e) => setQ(e.target.value)} autoFocus={autoFocus}
        placeholder={big ? `Search ${count} artifacts: Iznik tile, Cypriot jug, Ottoman kaftan…` : "Search artifacts"} aria-label="Search" />
      <div className="mode" role="radiogroup" aria-label="Search type">
        <button type="button" className={mode === "words" ? "on" : ""} onClick={() => setMode("words")} aria-pressed={mode === "words"}>Words</button>
        <button type="button" className={mode === "meaning" ? "on" : ""} onClick={() => setMode("meaning")} aria-pressed={mode === "meaning"}
          title="AI search: understands the meaning of your words and looks at the photos"><Sparkles size={13} /> Meaning</button>
      </div>
      <button type="button" className="icon-btn" onClick={() => fileRef.current.click()} title="Search with a photo" aria-label="Search with a photo">
        <Camera size={big ? 22 : 19} />
      </button>
      <input ref={fileRef} type="file" accept="image/*" hidden onChange={onPhoto} />
      {big && <button className="primary-btn">Search</button>}
      {error && <div className="error floating">{error}</div>}
    </form>
  );
}

// ---------------------------------------------------------------- header
const NAV = [["/", "Explore"], ["/?c=turkey", "Türkiye"], ["/?c=cyprus", "Cyprus"], ["/?c=foryou", "For you"], ["/contribute", "Contribute"]];

export function Header() {
  const { user, logout, requireLogin, profile, editName } = useAuth();
  const [theme, toggleTheme] = useTheme();
  const [menu, setMenu] = useState(false);
  const [drawer, setDrawer] = useState(false);
  const navigate = useNavigate();
  const loc = useLocation();
  const here = loc.pathname + loc.search;
  const home = loc.pathname === "/";
  useEffect(() => { setDrawer(false); setMenu(false); }, [here]);

  const go = (to) => (e) => {
    if ((to === "/?c=foryou" || to === "/contribute") && !user) {
      e.preventDefault();
      requireLogin(to === "/contribute" ? "Sign in to contribute an artifact." : "Sign in so we can learn what you like.");
    }
  };
  const active = (to) => (to === "/" ? here === "/" : here.startsWith(to));

  return (
    <header className="header">
      <div className="header-inner">
        <button className="icon-btn only-sm" onClick={() => setDrawer(!drawer)} aria-label="Menu">{drawer ? <X size={22} /> : <Menu size={22} />}</button>
        <Link to="/" className="brand">
          <span className="brand-mark"><Landmark size={20} /></span>
          <span className="brand-text"><strong>Museum Explorer</strong><small>Türkiye · Cyprus · the world</small></span>
        </Link>
        <nav className={`nav ${drawer ? "open" : ""}`}>
          {NAV.map(([to, label]) => (
            <Link key={label} to={to} onClick={go(to)} className={active(to) ? "active" : ""}>{label}</Link>
          ))}
        </nav>
        <div className="header-search">{!home && <SearchBox />}</div>
        <div className="header-right">
          <button className="icon-btn" onClick={toggleTheme} aria-label="Switch light / dark" title="Light / dark">
            {theme === "dark" ? <Sun size={19} /> : <Moon size={19} />}
          </button>
          {user === undefined ? null : user ? (
            <div className="avatar-wrap">
              <button className="avatar" onClick={() => setMenu((m) => !m)} aria-label="Account menu" aria-expanded={menu}>{(profile.display_name || user)[0].toUpperCase()}</button>
              {menu && (
                <div className="dropdown" onMouseLeave={() => setMenu(false)}>
                  <div className="dropdown-head"><span className="avatar small">{(profile.display_name || user)[0].toUpperCase()}</span>
                    <span className="ellipsis"><span className="block">{profile.display_name || user}</span><small className="faint ellipsis">{user}</small></span></div>
                  <button onClick={() => { setMenu(false); editName(); }}><User size={17} /> {profile.has_display_name ? "Change display name" : "Set your display name"}</button>
                  <Link to="/history"><Clock size={17} /> History</Link>
                  <Link to="/liked"><Heart size={17} /> Liked artifacts</Link>
                  <Link to="/contribute"><Upload size={17} /> My contributions</Link>
                  <button onClick={() => { logout(); navigate("/"); }}><LogOut size={17} /> Sign out</button>
                </div>
              )}
            </div>
          ) : (
            <button className="outline-btn" onClick={() => requireLogin()} aria-label="Sign in"><User size={17} /> <span className="hide-xs">Sign in</span></button>
          )}
        </div>
      </div>
      {!home && <div className="header-search-sm"><SearchBox /></div>}
    </header>
  );
}

export function Footer() {
  const count = useCount();
  return (
    <footer className="footer">
      <div><strong>Museum Explorer</strong> · {count} artifacts from The Met, the Cleveland Museum of Art, the V&amp;A,
        the Art Institute of Chicago and the Walters Art Museum, plus verified community contributions.</div>
      <div className="faint">AIE 491 Senior Project · Rafay Qureshi · Near East University</div>
    </footer>
  );
}

// ---------------------------------------------------------------- cards
export function Thumb({ src, alt, className = "" }) {
  const [failed, setFailed] = useState(false);
  if (!src || failed) return <div className={`thumb noimg ${className}`}><Landmark size={28} /></div>;
  return <img className={`thumb ${className}`} src={src} alt={alt || ""} loading="lazy" onError={() => setFailed(true)} />;
}

export const place = (a) => [a.culture && a.culture !== "Unknown" ? a.culture : null, a.material !== "Other" ? a.material : null]
  .filter(Boolean).join(" · ");

export function ArtifactCard({ a }) {
  return (
    <Link to={`/artifact/${a.index}`} className="card">
      <div className="frame">
        <Thumb src={a.image} alt={a.title} />
        {a.focus && <span className="tag">{a.focus === "Turkey" ? "Türkiye" : a.focus}</span>}
      </div>
      <div className="label">
        <h3 className="card-title">{a.title}</h3>
        <div className="card-meta">{place(a)}</div>
        <div className="card-meta faint">{a.date_label || " "}</div>
        <div className="card-source">{a.contributor ? `Contributed by ${a.contributor}` : a.museum}</div>
      </div>
    </Link>
  );
}

export function ArtifactRow({ a, extra }) {
  return (
    <Link to={`/artifact/${a.index}`} className="row">
      <div className="row-thumb"><Thumb src={a.image} alt={a.title} /></div>
      <div className="row-body">
        <h3 className="card-title">{a.title}</h3>
        <div className="card-meta">{place(a)}{a.date_label ? ` · ${a.date_label}` : ""}</div>
        <div className="card-source">{a.contributor ? `Contributed by ${a.contributor}` : a.museum}</div>
        {extra}
      </div>
    </Link>
  );
}

export function Grid({ items }) {
  return <div className="grid">{items.map((a) => <ArtifactCard key={a.index} a={a} />)}</div>;
}

export function SkeletonGrid({ n = 12 }) {
  return (
    <div className="grid">
      {Array.from({ length: n }, (_, k) => (
        <div className="card skeleton" key={k}><div className="frame"><div className="thumb" /></div><div className="sk-line" /><div className="sk-line short" /></div>
      ))}
    </div>
  );
}

export function AiBadge({ title }) {
  return <span className="ai-badge" title={title}><Sparkles size={12} /> AI</span>;
}

// ---------------------------------------------------------------- password field with show / hide
export function PasswordInput({ value, onChange, autoComplete, minLength }) {
  const [show, setShow] = useState(false);
  return (
    <div className="pw">
      <input type={show ? "text" : "password"} value={value} onChange={onChange} autoComplete={autoComplete} required minLength={minLength} />
      <button type="button" className="pw-eye" onClick={() => setShow(!show)} aria-label={show ? "Hide password" : "Show password"} title={show ? "Hide password" : "Show password"}>
        {show ? <EyeOff size={18} /> : <Eye size={18} />}
      </button>
    </div>
  );
}

// ---------------------------------------------------------------- sign in / sign up
export function AuthModal() {
  const { modal, closeModal, login, signup } = useAuth();
  const [tab, setTab] = useState("login");
  const [name, setName] = useState("");
  const [pw, setPw] = useState("");
  const [display, setDisplay] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => { setError(""); }, [modal, tab]);
  useEffect(() => {
    if (!modal) return undefined;
    const esc = (e) => e.key === "Escape" && closeModal();
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [modal, closeModal]);
  if (!modal) return null;

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    try {
      if (tab === "login") await login(name.trim(), pw); else await signup(name.trim(), pw, display.trim());
      setName(""); setPw(""); setDisplay("");
    }
    catch (err) { setError(err.message); }
    finally { setBusy(false); }
  };
  return (
    <div className="modal-back" onMouseDown={(e) => e.target === e.currentTarget && closeModal()}>
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="auth-title">
        <button className="icon-btn modal-x" onClick={closeModal} aria-label="Close"><X size={20} /></button>
        <div className="brand-mark big"><Landmark size={26} /></div>
        <h2 id="auth-title">{tab === "login" ? "Welcome back" : "Create your account"}</h2>
        <p className="muted">{modal.reason || "Save your history and likes, get artifacts recommended for you, and contribute to the collection."}</p>
        <div className="tabs">
          <button className={tab === "login" ? "on" : ""} onClick={() => setTab("login")}>Sign in</button>
          <button className={tab === "signup" ? "on" : ""} onClick={() => setTab("signup")}>Sign up</button>
        </div>
        <form onSubmit={submit} className="form">
          <label>Username or email
            <input value={name} onChange={(e) => setName(e.target.value)} autoComplete="username" required autoFocus maxLength={64} />
          </label>
          {tab === "signup" && (
            <label>Display name <span className="faint">(shown publicly, e.g. on your contributions)</span>
              <input value={display} onChange={(e) => setDisplay(e.target.value)} autoComplete="nickname" required minLength={2} maxLength={40} placeholder="e.g. Rafay Qureshi" />
            </label>
          )}
          <label>Password
            <PasswordInput value={pw} onChange={(e) => setPw(e.target.value)}
              autoComplete={tab === "login" ? "current-password" : "new-password"} minLength={tab === "signup" ? 6 : undefined} />
          </label>
          {tab === "signup" && <div className="hint">Username or email: 3–64 characters, no spaces; it is private and used only to sign in. Password: at least 6 characters.</div>}
          {error && <div className="error">{error}</div>}
          <button className="primary-btn" disabled={busy}>{busy ? "Please wait…" : tab === "login" ? "Sign in" : "Create account"}</button>
        </form>
        <p className="tiny">Passwords are stored only as salted PBKDF2 hashes.</p>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- infinite scroll helper
export function useInfinite(load, deps) {
  const [items, setItems] = useState([]);
  const [title, setTitle] = useState(null);
  const [done, setDone] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const sentinel = useRef(null);
  const busy = useRef(false);

  useEffect(() => {
    let alive = true;
    setItems([]); setDone(false); setError(null); setLoading(true); busy.current = true;
    load(0).then((d) => { if (!alive) return; setItems(d.items); setTitle(d.title); setDone(d.items.length < 24); })
      .catch((e) => alive && setError(e.message)).finally(() => { if (alive) { setLoading(false); busy.current = false; } });
    return () => { alive = false; };
  }, deps); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const el = sentinel.current;
    if (!el) return undefined;
    const obs = new IntersectionObserver(([e]) => {
      if (!e.isIntersecting || busy.current || done) return;
      busy.current = true;
      load(items.length).then((d) => { setItems((old) => [...old, ...d.items]); setDone(d.items.length < 24); })
        .catch(() => setDone(true)).finally(() => { busy.current = false; });
    }, { rootMargin: "600px" });
    obs.observe(el);
    return () => obs.disconnect();
  }, [items, done]); // eslint-disable-line react-hooks/exhaustive-deps

  return { items, title, done, loading, error, sentinel };
}

// ---------------------------------------------------------------- choose / change the public display name
export function NameModal() {
  const { nameModal, closeName, profile, saveDisplayName } = useAuth();
  const [name, setName] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => { if (nameModal) { setName(profile.has_display_name ? profile.display_name : ""); setError(""); } }, [nameModal]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!nameModal) return null;
  const submit = async (e) => {
    e.preventDefault(); setBusy(true);
    try { await saveDisplayName(name.trim()); closeName(); } catch (err) { setError(err.message); } finally { setBusy(false); }
  };
  return (
    <div className="modal-back" onMouseDown={(e) => e.target === e.currentTarget && closeName()}>
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="name-title">
        <button className="icon-btn modal-x" onClick={closeName} aria-label="Close"><X size={20} /></button>
        <h2 id="name-title">Your display name</h2>
        <p className="muted">This is the name people see, for example “Contributed by {name.trim() || "your name"}”. Your email or username stays private.</p>
        <form onSubmit={submit} className="form">
          <label>Display name<input value={name} onChange={(e) => setName(e.target.value)} required minLength={2} maxLength={40} autoFocus placeholder="e.g. Rafay Qureshi" /></label>
          {error && <div className="error">{error}</div>}
          <button className="primary-btn" disabled={busy}>{busy ? "Saving…" : "Save"}</button>
        </form>
      </div>
    </div>
  );
}
