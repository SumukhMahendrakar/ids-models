import { useEffect, useState } from "react";
import Dashboard from "./pages/Dashboard";
import DatasetExplorer from "./pages/DatasetExplorer";
import Upcoming from "./pages/Upcoming";
import ModelLab from "./pages/ModelLab";
import ExperimentConfig from "./pages/ExperimentConfig";
import TrainingMonitor from "./pages/TrainingMonitor";
import type { PreprocessConfig } from "./api";

export interface Draft {
  models: string[]; params: Record<string, Record<string, string | number>>;
  pre: Partial<PreprocessConfig>;
}
const DEFAULT_DRAFT: Draft = { models: ["lightgbm", "random_forest", "decision_tree"], params: {}, pre: { selection: "none", imbalance: "class_weight", scaler: "standard" } };

interface NavItem { id: string; label: string; phase: number }
export const NAV: NavItem[] = [
  { id: "dashboard", label: "Research Dashboard", phase: 1 },
  { id: "datasets", label: "Dataset Explorer", phase: 1 },
  { id: "lab", label: "Model Laboratory", phase: 3 },
  { id: "config", label: "Experiment Configuration", phase: 3 },
  { id: "monitor", label: "Training Monitor", phase: 3 },
  { id: "benchmark", label: "Model Benchmarking", phase: 7 },
  { id: "zeroday", label: "Zero-Day Evaluation Lab", phase: 5 },
  { id: "hybrid", label: "Hybrid Detection Lab", phase: 6 },
  { id: "explain", label: "Explainability", phase: 7 },
  { id: "reports", label: "Research Reports", phase: 8 },
];
const CURRENT_PHASE = 3;

const useRoute = () => {
  const read = () => location.hash.replace("#", "") || "dashboard";
  const [route, setRoute] = useState(read);
  useEffect(() => { const h = () => setRoute(read()); addEventListener("hashchange", h); return () => removeEventListener("hashchange", h); }, []);
  return route;
};

export default function App() {
  const route = useRoute();
  const [draft, setDraft] = useState<Draft>(DEFAULT_DRAFT);
  const item = NAV.find((n) => n.id === route) ?? NAV[0];
  return (
    <div className="flex min-h-full flex-col md:flex-row">
      <nav aria-label="Primary" className="bg-rail text-rail-text md:w-64 md:shrink-0 md:min-h-screen">
        <div className="px-5 pt-6 pb-5 border-b border-white/10">
          <div className="font-display text-xl font-bold text-white leading-tight">IDS Research<br />Platform</div>
          <p className="mt-2 text-xs leading-snug">False-positive rates and unseen-attack generalisation in ML/DL intrusion detection</p>
        </div>
        <ul className="py-2">
          {NAV.map((n) => {
            const ready = n.phase <= CURRENT_PHASE, active = n.id === item.id;
            return (
              <li key={n.id}>
                <a href={`#${n.id}`} aria-current={active ? "page" : undefined}
                   className={`flex items-baseline justify-between px-5 py-2.5 text-sm border-l-4 ${active ? "border-signal bg-white/10 text-white" : "border-transparent hover:bg-white/5"} ${ready ? "" : "opacity-60"}`}>
                  <span>{n.label}</span>
                  {!ready && <span className="text-[11px] num">Phase {n.phase}</span>}
                </a>
              </li>
            );
          })}
        </ul>
      </nav>
      <main className="flex-1 min-w-0 px-5 py-6 md:px-10 md:py-8">
        {item.id === "dashboard" ? <Dashboard /> : item.id === "datasets" ? <DatasetExplorer />
          : item.id === "lab" ? <ModelLab draft={draft} setDraft={setDraft} />
          : item.id === "config" ? <ExperimentConfig draft={draft} />
          : item.id === "monitor" ? <TrainingMonitor />
          : <Upcoming title={item.label} phase={item.phase} />}
      </main>
    </div>
  );
}
