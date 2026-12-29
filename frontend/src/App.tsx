import { useEffect, useState } from "react";
import { useApi, type Health, type Metadata } from "./lib/api";
import { StatusContext } from "./lib/status";
import About from "./pages/About";
import Analyze from "./pages/Analyze";
import Dataset from "./pages/Dataset";
import History from "./pages/History";
import Lab from "./pages/Lab";
import Models from "./pages/Models";
import Overview from "./pages/Overview";
import References from "./pages/References";

const NAV = [
  { path: "/", label: "Overview", Page: Overview },
  { path: "/analyze", label: "Analyze Logo", Page: Analyze },
  { path: "/lab", label: "Processing Lab", Page: Lab },
  { path: "/models", label: "Model Comparison", Page: Models },
  { path: "/dataset", label: "Dataset Intelligence", Page: Dataset },
  { path: "/references", label: "Reference Comparison", Page: References },
  { path: "/about", label: "Methodology", Page: About },
  { path: "/history", label: "Reports & History", Page: History },
];

function useHashPath() {
  const read = () => window.location.hash.replace(/^#/, "") || "/";
  const [path, setPath] = useState(read);
  useEffect(() => {
    const on = () => {
      setPath(read());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return path;
}

export default function App() {
  const path = useHashPath();
  const health = useApi<Health>("/api/v1/health");
  const metadata = useApi<Metadata>("/api/v1/metadata");
  const current = NAV.find((n) => n.path === path) ?? NAV[0];
  const status = {
    health: health.data,
    metadata: metadata.data,
    offline: !!health.error,
    reload: () => {
      health.reload();
      metadata.reload();
    },
  };
  useEffect(() => {
    document.title = `${current.label} · LogoGuard AI`;
  }, [current.label]);

  return (
    <StatusContext.Provider value={status}>
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-3 focus:z-50 focus:rounded focus:bg-white focus:px-3 focus:py-2" onClick={(e) => { e.preventDefault(); document.getElementById("main")?.focus(); }}>
        Skip to content
      </a>
      <div className="min-h-screen lg:grid lg:grid-cols-[248px_minmax(0,1fr)]">
        <aside className="no-print bg-navy-900 text-slate-200">
          <div className="lg:sticky lg:top-0">
          <div className="flex items-center gap-3 px-5 py-4">
            <svg viewBox="0 0 32 32" className="h-8 w-8 shrink-0" aria-hidden>
              <rect width="32" height="32" rx="7" fill="#12284a" />
              <path d="M16 6l8 3v6c0 5-3.4 9.3-8 11-4.6-1.7-8-6-8-11V9z" fill="none" stroke="#22d3ee" strokeWidth="2.2" />
            </svg>
            <div>
              <div className="font-semibold text-white">LogoGuard AI</div>
              <div className="text-xs text-slate-400">Fake or Real Logo Detection</div>
            </div>
          </div>
          <nav aria-label="Main" className="overflow-x-auto px-3 pb-3 lg:pb-0">
            <ul className="flex gap-1 lg:flex-col">
              {NAV.map((n) => (
                <li key={n.path}>
                  <a
                    href={`#${n.path}`}
                    aria-current={n === current ? "page" : undefined}
                    className={`block whitespace-nowrap rounded-md px-3 py-2 text-sm ${n === current ? "bg-navy-700 font-semibold text-white" : "text-slate-300 hover:bg-navy-800 hover:text-white"}`}
                  >
                    {n.label}
                  </a>
                </li>
              ))}
            </ul>
          </nav>
          <div className="hidden px-5 py-4 text-xs text-slate-400 lg:block">
            <StatusLine health={health.data} offline={!!health.error} />
            <p className="mt-3 leading-relaxed">Research prototype · Malla Reddy University · Data Science Batch 04</p>
          </div>
          </div>
        </aside>
        <div className="min-w-0">
          {health.data?.demo_only && (
            <div role="status" className="no-print border-b border-amber-300 bg-amber-50 px-4 py-2 text-sm text-amber-950 sm:px-8">
              <b>DEMO-ONLY mode:</b> no verified trained model is loaded, so predictions are disabled. The processing lab and dataset pages still work. Train with <code>python scripts/run_all.py</code>.
            </div>
          )}
          {health.error && (
            <div role="alert" className="no-print border-b border-red-300 bg-red-50 px-4 py-2 text-sm text-red-900 sm:px-8">
              Cannot reach the API ({health.error.message}). Start it with <code>uvicorn backend.app.main:app --port 8000</code>.{" "}
              <button className="underline" onClick={status.reload}>
                Retry
              </button>
            </div>
          )}
          <main id="main" tabIndex={-1} className="mx-auto max-w-6xl px-4 py-6 outline-none sm:px-8 sm:py-8">
            <current.Page />
          </main>
        </div>
      </div>
    </StatusContext.Provider>
  );
}

function StatusLine({ health, offline }: { health?: Health; offline: boolean }) {
  if (offline) return <span className="text-red-300">● API offline</span>;
  if (!health) return <span>● checking API…</span>;
  return (
    <span>
      <span className={health.ready ? "text-emerald-300" : "text-amber-300"}>●</span> {health.ready ? `Serving ${health.default_model?.name}` : "Demo-only (no model)"}
    </span>
  );
}
