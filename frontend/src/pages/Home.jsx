import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api } from "../lib/api.js";
import { useAuth, useCount } from "../lib/auth.jsx";
import { Grid, SearchBox, SkeletonGrid, Thumb, useInfinite } from "../components/ui.jsx";

const COLLECTIONS = [
  ["turkey", "Türkiye", "Anatolian, Ottoman and Seljuk works"],
  ["cyprus", "Cyprus", "From the Bronze Age to the Venetians"],
  ["ottoman", "Ottoman", "1299–1923: Iznik, textiles, metalwork"],
  ["ancient", "Ancient world", "Before the Common Era"],
  ["ceramic", "Ceramics", "Pottery, tiles and porcelain"],
  ["textile", "Textiles", "Carpets, silks and embroidery"],
];
const TABS = [["all", "Today's selection"], ["foryou", "For you"], ["turkey", "Türkiye"], ["cyprus", "Cyprus"], ["ottoman", "Ottoman"],
  ["ancient", "Ancient"], ["ceramic", "Ceramics"], ["textile", "Textiles"], ["metal", "Metalwork"], ["stone", "Stone"],
  ["glass", "Glass"], ["community", "Community"], ["popular", "Most liked"]];

function CollectionTile({ id, name, text, onPick }) {
  const [img, setImg] = useState(null);
  useEffect(() => { api.feed(id, 0).then((d) => setImg(d.items[0]?.image)).catch(() => {}); }, [id]);
  return (
    <button className="collection" onClick={() => onPick(id)}>
      <Thumb src={img} alt="" />
      <span className="collection-text"><strong>{name}</strong><small>{text}</small></span>
    </button>
  );
}

export default function Home() {
  const [params, setParams] = useSearchParams();
  const { user, requireLogin } = useAuth();
  const count = useCount();
  const filter = params.get("c") || "all";
  const { items, title, loading, error, done, sentinel } = useInfinite((offset) => api.feed(filter, offset), [filter, user]);

  const pick = (c) => {
    if (c === "foryou" && !user) return requireLogin("Sign in so we can learn what you like and recommend artifacts for you.");
    setParams(c === "all" ? {} : { c });
    if (c !== "all") setTimeout(() => document.getElementById("browse")?.scrollIntoView({ behavior: "smooth" }), 50);
  };
  const heading = title || TABS.find(([c]) => c === filter)?.[1];

  return (
    <div>
      {filter === "all" && (
        <section className="hero">
          <div className="hero-inner">
            <p className="eyebrow">Five museums · one collection</p>
            <h1>Find the artifacts that belong together</h1>
            <p className="hero-sub">Search {count} objects, including every Turkish and Cypriot artifact in the open collections of The Met,
              Cleveland, the V&amp;A, Chicago and the Walters. Open one to see its five closest relatives.</p>
            <SearchBox big />
            <div className="hero-links">
              Try: <Link to="/search?q=iznik%20tile&mode=words">Iznik tile</Link> · <Link to="/search?q=cypriot%20jug&mode=words">Cypriot jug</Link> ·{" "}
              <Link to="/search?q=a%20horse%20made%20of%20clay&mode=meaning">a horse made of clay</Link> · or use the camera to search with a photo
            </div>
          </div>
        </section>
      )}

      <div className="page">
        {filter === "all" && (
          <section>
            <h2 className="section-title">Collections</h2>
            <div className="collections">
              {COLLECTIONS.map(([id, name, text]) => <CollectionTile key={id} id={id} name={name} text={text} onPick={pick} />)}
            </div>
          </section>
        )}

        <section id="browse">
          <div className="tabs-row" role="tablist">
            {TABS.map(([c, label]) => (
              <button key={c} role="tab" aria-selected={filter === c} className={`tab ${filter === c ? "on" : ""}`} onClick={() => pick(c)}>{label}</button>
            ))}
          </div>
          <h2 className="section-title">{heading}</h2>
          {filter === "foryou" && !loading && !title && (
            <div className="notice">Open or like a few artifacts first: your recommendations learn from what you view (×1) and like (×3).</div>
          )}
          {error && <div className="error">{error}</div>}
          {loading ? <SkeletonGrid /> : items.length ? <Grid items={items} /> : !error && (
            <div className="empty">
              <h3>Nothing here yet</h3>
              {filter === "community" && <p>Be the first: <Link to="/contribute">contribute an artifact</Link>.</p>}
              {filter === "popular" && <p>Like artifacts to see them here.</p>}
            </div>
          )}
          {!done && !loading && <div ref={sentinel} className="loading-more">Loading more…</div>}
        </section>
      </div>
    </div>
  );
}
