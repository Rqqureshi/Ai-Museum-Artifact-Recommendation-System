import { useEffect } from "react";
import { Route, Routes, useLocation } from "react-router-dom";
import { AuthModal, Footer, Header, NameModal } from "./components/ui.jsx";
import Home from "./pages/Home.jsx";
import SearchPage from "./pages/Search.jsx";
import ArtifactPage from "./pages/Artifact.jsx";
import PhotoPage from "./pages/Photo.jsx";
import { HistoryPage, LikedPage } from "./pages/Library.jsx";
import ContributePage from "./pages/Contribute.jsx";

export default function App() {
  const location = useLocation();
  useEffect(() => { window.scrollTo(0, 0); }, [location.pathname, location.search]);

  return (
    <div className="app">
      <Header />
      <main className="main">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/search" element={<SearchPage />} />
          <Route path="/artifact/:id" element={<ArtifactPage />} />
          <Route path="/photo" element={<PhotoPage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/liked" element={<LikedPage />} />
          <Route path="/contribute" element={<ContributePage />} />
          <Route path="*" element={<div className="empty"><h2>Page not found</h2></div>} />
        </Routes>
      </main>
      <Footer />
      <AuthModal />
      <NameModal />
    </div>
  );
}
