import { useEffect, useState } from "react";
import Home from "./pages/Home";
import Demo from "./pages/Demo";
import HowItWorks from "./pages/HowItWorks";
import Results from "./pages/Results";
import DetailedResults from "./pages/DetailedResults";
import About from "./pages/About";
import Dashboard from "./pages/Dashboard";
import DatasetExplorer from "./pages/DatasetExplorer";
import ModelLab from "./pages/ModelLab";
import ExperimentConfig from "./pages/ExperimentConfig";
import TrainingMonitor from "./pages/TrainingMonitor";
import ZeroDayLab from "./pages/ZeroDayLab";
import HybridLab from "./pages/HybridLab";
import Benchmark from "./pages/Benchmark";
import Explainability from "./pages/Explainability";
import Reports from "./pages/Reports";
import { ErrorBoundary } from "./components/ui";
import type { PreprocessConfig } from "./api";

export interface Draft {
  models: string[]; params: Record<string, Record<string, unknown>>;
  pre: Partial<PreprocessConfig>;
}
const DEFAULT_DRAFT: Draft = { models: ["lightgbm", "random_forest", "decision_tree"], params: {}, pre: { selection: "none", imbalance: "class_weight", scaler: "standard" } };

/** The presentation site (top bar) */
const SITE = [
  { id: "home", label: "Home" },
  { id: "demo", label: "Live demo" },
  { id: "how", label: "How it works" },
  { id: "results", label: "Results" },
  { id: "details", label: "Detailed results" },
  { id: "about", label: "About" },
];
/** The research lab (sidebar). Ids are kept from earlier phases so existing links (#lab, #config, #monitor) still work. */
export const LAB = [
  { id: "dashboard", label: "Overview", phase: 1 },
  { id: "datasets", label: "Datasets", phase: 1 },
  { id: "lab", label: "Choose models", phase: 3 },
  { id: "config", label: "Configure & run", phase: 3 },
  { id: "monitor", label: "Training monitor", phase: 3 },
  { id: "zeroday", label: "Zero-day lab", phase: 5 },
  { id: "hybrid", label: "Hybrid detector", phase: 6 },
  { id: "benchmark", label: "Benchmarking", phase: 7 },
  { id: "explain", label: "Explainability", phase: 7 },
  { id: "reports", label: "Reports", phase: 8 },
];


const useRoute = () => {
  const read = () => location.hash.replace(/^#\/?/, "") || "home";
  const [route, setRoute] = useState(read);
  useEffect(() => {
    const h = () => { setRoute(read()); window.scrollTo(0, 0); };
    addEventListener("hashchange", h);
    return () => removeEventListener("hashchange", h);
  }, []);
  return route;
};

const TITLES: Record<string, string> = Object.fromEntries([...SITE, ...LAB].map((x) => [x.id, x.label]));

export default function App() {
  const route = useRoute();
  const [draft, setDraft] = useState<Draft>(DEFAULT_DRAFT);
  const inLab = LAB.some((l) => l.id === route);
  const page = SITE.some((s) => s.id === route) || inLab ? route : "home";
  useEffect(() => {
    const active = document.querySelector<HTMLElement>('nav[aria-label="Research lab"] a[aria-current]');
    if (active && active.offsetLeft + active.offsetWidth > window.innerWidth) {
      active.scrollIntoView({ block: "nearest", inline: "center" });
    }
  }, [page]);
  useEffect(() => { document.title = `${TITLES[page]} · IDS Research Platform`; }, [page]);

  return (
    <div className="min-h-screen flex flex-col">
      <a href="#main" onClick={(e) => { e.preventDefault(); document.getElementById("main")?.focus(); }}
         className="sr-only focus:not-sr-only focus:absolute focus:m-2 focus:z-50 btn btn-primary">Skip to content</a>
      <header className="bg-paper border-b border-rule sticky top-0 z-40">
        <div className="mx-auto max-w-6xl px-4 md:px-6 h-16 flex items-center gap-3 lg:gap-6">
          <a href="#home" className="flex items-center gap-2.5 shrink-0" aria-label="IDS Research Platform, home">
            <span className="h-8 w-8 rounded-lg bg-signal grid place-items-center" aria-hidden>
              <svg viewBox="0 0 32 32" className="h-5 w-5"><path d="M9 17l5 5 9-12" stroke="white" strokeWidth="3.2" fill="none" strokeLinecap="round" strokeLinejoin="round" /></svg>
            </span>
            <span className="font-semibold whitespace-nowrap hidden lg:block">IDS Research Platform</span>
          </a>
          <nav aria-label="Site" className="flex-1 min-w-0 overflow-x-auto [scrollbar-width:none]">
            <ul className="flex gap-1 text-sm whitespace-nowrap">
              {SITE.map((s) => (
                <li key={s.id}>
                  <a href={`#${s.id}`} aria-current={page === s.id ? "page" : undefined}
                     className={`block px-2.5 lg:px-3 py-2 rounded-md ${page === s.id ? "bg-signal-soft text-signal font-medium" : "text-muted hover:text-ink hover:bg-faint"}`}>{s.label}</a>
                </li>
              ))}
            </ul>
          </nav>
          <a href="#dashboard" aria-current={inLab ? "page" : undefined}
             className={`shrink-0 text-sm px-3 py-2 rounded-md border ${inLab ? "border-signal text-signal" : "border-rule text-muted hover:text-ink"}`}><span className="hidden lg:inline">Research lab</span><span className="lg:hidden">Lab</span></a>
        </div>
      </header>

      {inLab ? (
        <div className="mx-auto w-full max-w-7xl px-4 md:px-6 py-6 flex flex-col md:flex-row gap-6 flex-1">
          <nav aria-label="Research lab" className="md:w-56 shrink-0">
            <p className="eyebrow px-3 mb-2">Research lab</p>
            <ul className="flex md:flex-col gap-1 overflow-x-auto text-sm">
              {LAB.map((n) => {
                const active = n.id === page;
                return (
                  <li key={n.id}>
                    <a href={`#${n.id}`} aria-current={active ? "page" : undefined}
                       className={`flex justify-between gap-3 whitespace-nowrap px-3 py-2 rounded-md ${active ? "bg-paper border border-rule font-medium" : "text-muted hover:text-ink hover:bg-faint"}`}>
                      <span>{n.label}</span>
                    </a>
                  </li>
                );
              })}
            </ul>
          </nav>
          <main id="main" tabIndex={-1} className="flex-1 min-w-0 outline-none">
            <ErrorBoundary resetKey={page}>
              {page === "dashboard" ? <Dashboard /> : page === "datasets" ? <DatasetExplorer />
                : page === "lab" ? <ModelLab draft={draft} setDraft={setDraft} />
                : page === "config" ? <ExperimentConfig draft={draft} />
                : page === "monitor" ? <TrainingMonitor />
                : page === "zeroday" ? <ZeroDayLab />
                : page === "hybrid" ? <HybridLab />
                : page === "benchmark" ? <Benchmark />
                : page === "explain" ? <Explainability />
                : <Reports />}
            </ErrorBoundary>
          </main>
        </div>
      ) : (
        <main id="main" tabIndex={-1} className="mx-auto w-full max-w-6xl px-4 md:px-6 py-10 md:py-14 flex-1 outline-none">
          <ErrorBoundary resetKey={page}>
            {page === "home" ? <Home /> : page === "demo" ? <Demo /> : page === "how" ? <HowItWorks />
              : page === "results" ? <Results /> : page === "details" ? <DetailedResults /> : <About />}
          </ErrorBoundary>
        </main>
      )}

      <footer className="border-t border-rule bg-paper">
        <div className="mx-auto max-w-6xl px-4 md:px-6 py-6 text-sm text-muted flex flex-wrap gap-x-6 gap-y-2 justify-between">
          <span>M.Tech Minor Project · RV College of Engineering</span>
          <span>Every number on this site is read from the project's results files or computed live.</span>
        </div>
      </footer>
    </div>
  );
}
