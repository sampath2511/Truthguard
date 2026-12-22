import { useEffect, useState } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import { fetchHealth } from "./api";
import { ClaimsPage } from "./pages/ClaimsPage";
import { ConflictsPage } from "./pages/ConflictsPage";
import { DocumentsPage } from "./pages/DocumentsPage";
import { SearchPage } from "./pages/SearchPage";
import { UploadPage } from "./pages/UploadPage";

type HealthState = "checking" | "online" | "offline";

export function App() {
  const [health, setHealth] = useState<HealthState>("checking");

  useEffect(() => {
    let activeController: AbortController | null = null;

    const check = () => {
      activeController?.abort();
      const controller = new AbortController();
      activeController = controller;
      fetchHealth(controller.signal)
        .then((res) => {
          setHealth(res.status === "ok" ? "online" : "offline");
        })
        .catch((err) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setHealth("offline");
        });
    };

    check();
    const intervalId = window.setInterval(check, 10000);

    return () => {
      window.clearInterval(intervalId);
      activeController?.abort();
    };
  }, []);

  const statusLabel =
    health === "online"
      ? "Backend connected"
      : health === "offline"
        ? "Backend offline"
        : "Checking backend...";

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="header-inner">
          <div className="brand-group">
            <span className="brand-title">TruthGuard</span>
            <span className="brand-tag">Truth Ledger</span>
          </div>

          <nav className="nav-links" aria-label="Primary navigation">
            <NavLink to="/" end className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}>
              Upload
            </NavLink>
            <NavLink to="/documents" className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}>
              Documents
            </NavLink>
            <NavLink to="/claims" className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}>
              Claims
            </NavLink>
            <NavLink to="/conflicts" className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}>
              Conflicts
            </NavLink>
            <NavLink to="/search" className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}>
              Search
            </NavLink>
          </nav>

          <div className="header-status-group">
            <div className="health-pill" title={statusLabel}>
              <span className={`status-dot status-${health}`} aria-hidden="true" />
              <span className="status-text">{statusLabel}</span>
            </div>
          </div>
        </div>
      </header>

      <main className="app-main">
        <Routes>
          <Route path="/" element={<UploadPage />} />
          <Route path="/documents" element={<DocumentsPage />} />
          <Route path="/claims" element={<ClaimsPage />} />
          <Route path="/conflicts" element={<ConflictsPage />} />
          <Route path="/search" element={<SearchPage />} />
        </Routes>
      </main>
    </div>
  );
}

export default App;
