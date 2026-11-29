import { useEffect, useState } from "react";
import { api3, type Algo, type Catalog } from "../api";
import type { Draft } from "../App";

const SELECTION = ["none", "variance", "correlation", "mutual_info", "rfe", "pca"];
const IMBALANCE = ["class_weight", "none", "random_under", "random_over", "smote"];

function ParamEditor({ algo, values, onChange }: { algo: Algo; values: Record<string, string | number>; onChange: (k: string, v: string) => void }) {
  return (
    <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 mt-3">
      {Object.entries(algo.defaults).map(([k, def]) => (
        <label key={k} className="block text-xs text-muted">{k} <span className="text-[11px]">(default {String(def)})</span>
          <input value={String(values[k] ?? def)} onChange={(e) => onChange(k, e.target.value)} className="mt-0.5 w-full border border-rule bg-paper px-2 py-1 text-sm text-ink" />
        </label>
      ))}
    </div>
  );
}

export default function ModelLab({ draft, setDraft }: { draft: Draft; setDraft: (d: Draft) => void }) {
  const [cat, setCat] = useState<Catalog | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { api3.catalog().then(setCat).catch((e) => setErr(e.message)); }, []);
  if (err) return <p role="alert" className="text-danger">{err}</p>;
  if (!cat) return <p className="text-muted">Loading…</p>;

  const toggle = (k: string) => setDraft({ ...draft, models: draft.models.includes(k) ? draft.models.filter((m) => m !== k) : [...draft.models, k] });
  const setParam = (model: string, k: string, v: string) => {
    const algo = cat.algorithms.find((a) => a.key === model)!;
    const cur = { ...(draft.params[model] ?? {}) };
    if (v === String(algo.defaults[k])) delete cur[k]; else cur[k] = v === "" || isNaN(Number(v)) ? v : Number(v);
    setDraft({ ...draft, params: { ...draft.params, [model]: cur } });
  };
  const setPre = (p: Record<string, unknown>) => setDraft({ ...draft, pre: { ...draft.pre, ...p } });
  const sel = draft.pre.selection ?? "none";

  return (
    <div className="max-w-5xl">
      <h1 className="font-display text-3xl font-bold">Model Laboratory</h1>
      <p className="mt-2 text-muted max-w-2xl">Choose which algorithms to compare and how features and class imbalance are handled. Every selected model receives byte-identical train/validation/test matrices, so differences come from the model alone. Datasets, data budget, tuning and run settings are on the next page.</p>

      <section className="mt-6">
        <h2 className="font-display text-xl font-bold">Traditional algorithms ({draft.models.length} selected)</h2>
        <ul className="mt-2 divide-y divide-rule border-y border-rule">
          {cat.algorithms.map((a) => {
            const on = draft.models.includes(a.key);
            return (
              <li key={a.key} className="py-3">
                <label className="flex items-start gap-3 cursor-pointer">
                  <input type="checkbox" checked={on} onChange={() => toggle(a.key)} className="mt-1" />
                  <span className="flex-1">
                    <span className="font-medium">{a.display}</span>
                    <span className="ml-2 text-xs text-muted">{a.tags.join(", ")}{a.train_cap ? ` · training capped at ${a.train_cap.toLocaleString()} rows` : " · trains on the full split"}</span>
                    <span className="block text-sm text-muted">{a.notes}</span>
                  </span>
                </label>
                {on && <div className="ml-7"><ParamEditor algo={a} values={draft.params[a.key] ?? {}} onChange={(k, v) => setParam(a.key, k, v)} />
                  <p className="text-xs text-muted mt-2">Fixed values used when tuning is off, and as the base when tuning is on. Search space when tuning: {Object.entries(a.random_space).map(([k, v]) => `${k} ${v}`).join("; ")}</p></div>}
              </li>
            );
          })}
        </ul>
        <p className="text-xs text-muted mt-2">Deep-learning (Phase 4) and anomaly-detection (Phase 5) models will appear here.</p>
      </section>

      <section className="mt-8 grid sm:grid-cols-2 gap-6 max-w-2xl">
        <div>
          <h2 className="font-display text-xl font-bold">Feature selection</h2>
          <select value={sel} onChange={(e) => setPre({ selection: e.target.value })} className="mt-2 w-full border border-rule bg-paper px-2 py-1.5 text-sm">{SELECTION.map((o) => <option key={o}>{o}</option>)}</select>
          {["variance", "mutual_info", "rfe", "pca"].includes(sel) && (
            <label className="block text-sm mt-2">{sel === "pca" ? "Components (blank = 95% variance)" : "Features to keep"}
              <input type="number" value={draft.pre.n_features ?? ""} onChange={(e) => setPre({ n_features: e.target.value === "" ? null : Number(e.target.value) })} className="mt-1 w-full border border-rule bg-paper px-2 py-1.5" /></label>)}
          <p className="text-xs text-muted mt-1">Fitted on the training split only. RFE is slow on large data (it uses a 30k-row train subsample).</p>
        </div>
        <div>
          <h2 className="font-display text-xl font-bold">Imbalance handling</h2>
          <select value={draft.pre.imbalance ?? "class_weight"} onChange={(e) => setPre({ imbalance: e.target.value })} className="mt-2 w-full border border-rule bg-paper px-2 py-1.5 text-sm">{IMBALANCE.map((o) => <option key={o}>{o}</option>)}</select>
          <p className="text-xs text-muted mt-1">Applied to training data only. On millions of rows class weights are the practical default; SMOTE and random oversampling are refused when they would exceed the row limit.</p>
        </div>
      </section>
      <a href="#config" className="inline-block mt-8 bg-signal text-white px-4 py-2 text-sm font-medium">Next: configure the experiment</a>
    </div>
  );
}
