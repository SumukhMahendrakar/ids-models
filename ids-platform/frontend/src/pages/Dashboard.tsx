import { useEffect, useState } from "react";
import { api, fmtInt, type DatasetSummary, type Summary } from "../api";

const PHASES = [
  "Foundation, API, dataset upload and profiling",
  "Dataset engineering and leakage-safe preprocessing",
  "Seven traditional ML models, tuning, persistence",
  "Six deep-learning architectures",
  "Anomaly detectors and leave-one-attack-class-out evaluation",
  "Hybrid supervised–unsupervised framework and fixed-FPR calibration",
  "Statistics, SHAP explainability, computational benchmarking",
  "Integrated reports (PDF/CSV) and end-to-end validation",
];

function Readout({ label, value, note }: { label: string; value: string | null; note: string }) {
  return (
    <div className="py-4 pr-6">
      <dt className="text-sm text-muted">{label}</dt>
      <dd className={`font-display text-4xl font-bold num mt-1 ${value === null ? "text-rule" : ""}`}>{value ?? "–"}</dd>
      <p className="text-xs text-muted mt-1">{note}</p>
    </div>
  );
}

export default function Dashboard() {
  const [s, setS] = useState<Summary | null>(null);
  const [ds, setDs] = useState<DatasetSummary[]>([]);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { Promise.all([api.summary(), api.datasets()]).then(([a, b]) => { setS(a); setDs(b); }).catch((e) => setErr(e.message)); }, []);

  if (err) return <p role="alert" className="text-danger">Cannot reach the backend: {err}. Start it with <code>uvicorn app.main:app --reload</code> in <code>backend/</code>.</p>;
  if (!s) return <p className="text-muted">Loading…</p>;

  return (
    <div className="max-w-5xl">
      <h1 className="font-display text-3xl font-bold">Research lab overview</h1>
      <p className="mt-2 text-muted max-w-2xl">Every figure below is read from persisted experiment records. A dash means no completed experiment has produced that measurement yet.</p>

      <dl className="mt-6 grid grid-cols-2 lg:grid-cols-4 border-y border-rule divide-x divide-rule [&>div]:pl-6 [&>div:first-child]:pl-0">
        <Readout label="Datasets loaded" value={fmtInt(s.datasets_loaded)} note={s.datasets_loaded ? "profiled and stored" : "upload one in Dataset Explorer"} />
        <Readout label="Experiments completed" value={fmtInt(s.experiments_completed)} note={`${s.models_trained} distinct models trained${s.experiments_running ? `, ${s.experiments_running} running` : ""}`} />
        <Readout label="Best false-positive rate" value={s.best_fpr === null ? null : `${(s.best_fpr * 100).toFixed(2)}%`} note={s.best_fpr === null ? "run experiments in the Model Laboratory" : `${s.best_fpr_model}; lowest among models with recall ≥ ${(s.best_fpr_min_recall * 100).toFixed(0)}%`} />
        <Readout label="Unseen-attack detection" value={s.unseen_detection_rate === null ? null : `${(s.unseen_detection_rate * 100).toFixed(1)}%`} note={s.unseen_detection_rate === null ? "run a batch in the Zero-day lab" : "best held-out category"} />
      </dl>

      <section className="mt-8 grid gap-10 lg:grid-cols-2">
        <div>
          <h2 className="font-display text-xl font-bold">Best-performing model</h2>
          <p className="mt-2 text-sm">{s.best_model ? <>{s.best_model.name} <span className="text-muted">(F1 {s.best_model.f1.toFixed(4)})</span></> : <span className="text-muted">None yet. Selected by F1 among completed experiments.</span>}</p>

          <h2 className="font-display text-xl font-bold mt-8">Latest experiment activity</h2>
          {s.recent.length === 0 ? <p className="mt-2 text-sm text-muted">No experiments recorded.</p> : (
            <ul className="mt-2 divide-y divide-rule border-y border-rule text-sm">
              {s.recent.map((e) => <li key={e.id} className="py-2 flex justify-between gap-4"><span>{e.name}</span><span className="text-muted">{e.status}</span></li>)}
            </ul>
          )}

          <h2 className="font-display text-xl font-bold mt-8">Datasets</h2>
          {ds.length === 0 ? <p className="mt-2 text-sm text-muted">Nothing uploaded yet.</p> : (
            <ul className="mt-2 divide-y divide-rule border-y border-rule text-sm">
              {ds.map((d) => <li key={d.id} className="py-2 flex justify-between gap-4"><span>{d.name} <span className="text-muted">v{d.version}</span></span><span className="num text-muted">{fmtInt(d.n_rows)} rows</span></li>)}
            </ul>
          )}
        </div>

        <div>
          <h2 className="font-display text-xl font-bold">Build roadmap</h2>
          <ol className="mt-2 border-l-2 border-rule">
            {PHASES.map((p, i) => (
              <li key={p} className={`relative pl-5 py-2 text-sm ${i <= 4 ? "" : "text-muted"}`}>
                <span className={`absolute -left-[7px] top-3.5 h-3 w-3 rounded-full ${i <= 4 ? "bg-signal" : "bg-ground border-2 border-rule"}`} />
                <span className="num font-medium">Phase {i + 1}.</span> {p}{i === 4 && <span className="ml-2 text-signal font-medium">current</span>}
              </li>
            ))}
          </ol>
        </div>
      </section>
    </div>
  );
}
