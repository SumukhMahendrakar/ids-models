import { useEffect, useState } from "react";
import Home from "./pages/Home";
import Demo from "./pages/Demo";
import Results from "./pages/Results";
import DetailedResults from "./pages/DetailedResults";
import { ErrorBoundary } from "./components/ui";
import type { PreprocessConfig } from "./api";

/** Kept because the (now unlinked) ModelLab / ExperimentConfig pages import this type. */
export interface Draft {
  models: string[]; params: Record<string, Record<string, unknown>>;
  pre: Partial<PreprocessConfig>;
}

const TITLE = "Evaluating Traditional & Deep Learning IDS Models";
const PAGES = [
  { id: "home", label: "Home" },
  { id: "results", label: "Results" },
  { id: "details", label: "All metrics" },
  { id: "demo", label: "Live demo" },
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

export default function App() {
  const route = useRoute();
  const page = PAGES.some((p) => p.id === route) ? route : "home";
  useEffect(() => { document.title = page === "home" ? TITLE : `${PAGES.find((p) => p.id === page)?.label} · ${TITLE}`; }, [page]);

  return (
    <div className="min-h-screen flex flex-col">
      <header className="bg-paper border-b border-rule sticky top-0 z-40">
        <div className="mx-auto max-w-6xl px-4 md:px-6 h-16 flex items-center gap-4">
          <a href="#home" className="font-semibold text-sm md:text-base leading-tight shrink min-w-0 hidden sm:block">{TITLE}</a>
          <nav aria-label="Pages" className="flex-1 min-w-0 overflow-x-auto [scrollbar-width:none]">
            <ul className="flex gap-1 text-sm whitespace-nowrap sm:justify-end">
              {PAGES.map((p) => (
                <li key={p.id}>
                  <a href={`#${p.id}`} aria-current={page === p.id ? "page" : undefined}
                     className={`block px-3 py-2 rounded-md ${page === p.id ? "bg-signal-soft text-signal font-medium" : "text-muted hover:text-ink hover:bg-faint"}`}>{p.label}</a>
                </li>
              ))}
            </ul>
          </nav>
        </div>
      </header>

      <main id="main" tabIndex={-1} className="mx-auto w-full max-w-6xl px-4 md:px-6 py-8 flex-1 outline-none">
        <ErrorBoundary resetKey={page}>
          {page === "home" ? <Home /> : page === "demo" ? <Demo /> : page === "results" ? <Results /> : <DetailedResults />}
        </ErrorBoundary>
      </main>
    </div>
  );
}
