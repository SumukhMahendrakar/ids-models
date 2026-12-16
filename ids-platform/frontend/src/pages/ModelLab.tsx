import { useEffect, useState } from "react";
import { api3, type Algo, type Catalog } from "../api";
import type { Draft } from "../App";

const SELECTION = ["none", "variance", "correlation", "mutual_info", "rfe", "pca"];
const IMBALANCE = ["class_weight", "none", "random_under", "random_over", "smote"];
const CHOICES: Record<string, string[]> = {
  optimizer: ["adam", "adamw", "sgd", "rmsprop"], scheduler: ["plateau", "cosine", "step", "none"],
  device: ["auto", "cpu", "cuda", "mps"], feature_order: ["mi_desc", "pipeline"], activation: ["relu", "leaky_relu", "gelu"],
};

const show = (v: unknown) => (Array.isArray(v) ? v.join(", ") : v === null ? "" : String(v));
/** Turn the text a user typed back into the type of the default (list of ints, boolean, number, string). */
function parse(def: unknown, text: string): unknown {
  if (Array.isArray(def)) return text.split(",").map((x) => x.trim()).filter(Boolean).map(Number);
  if (typeof def === "boolean") return text === "true";
  if (typeof def === "number" || def === null) return text.trim() === "" ? null : Number.isNaN(Number(text)) ? text : Number(text);
  return text;
}

function ParamEditor({ algo, values, onChange }: { algo: Algo; values: Record<string, unknown>; onChange: (k: string, v: unknown) => void }) {
  return (
    <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 mt-3">
      {Object.entries(algo.defaults).map(([k, def]) => {
        const cur = k in values ? values[k] : def;
        const common = "mt-0.5 w-full border border-rule bg-paper px-2 py-1 text-sm text-ink";
        return (
          <label key={k} className="block text-xs text-muted">{k} <span className="text-[11px]">(default {show(def) || "none"})</span>
            {CHOICES[k] ? <select value={show(cur)} onChange={(e) => onChange(k, e.target.value)} className={common}>{CHOICES[k].map((o) => <option key={o}>{o}</option>)}</select>
              : typeof def === "boolean" ? <select value={String(cur)} onChange={(e) => onChange(k, e.target.value === "true")} className={common}><option>false</option><option>true</option></select>
              : <input value={show(cur)} onChange={(e) => onChange(k, parse(def, e.target.value))} className={common} />}
          </label>
        );
      })}
    </div>
  );
}

function AlgoList({ algos, draft, toggle, setParam, deep }: { algos: Algo[]; draft: Draft; toggle: (k: string) => void; setParam: (m: string, k: string, v: unknown) => void; deep?: boolean }) {
  return (
    <ul className="mt-2 divide-y divide-rule border-y border-rule">
      {algos.map((a) => {
        const on = draft.models.includes(a.key);
        return (
          <li key={a.key} className="py-3">
            <label className="flex items-start gap-3 cursor-pointer">
              <input type="checkbox" checked={on} onChange={() => toggle(a.key)} className="mt-1" />
              <span className="flex-1">
                <span className="font-medium">{a.display}</span>
                <span className="ml-2 text-xs text-muted">{a.tags.join(", ")}{deep ? (a.unsupervised ? " · trains on benign rows only" : " · epochs use a rotating sample of rows") : a.train_cap ? ` · training capped at ${a.train_cap.toLocaleString()} rows` : " · trains on the full split"}</span>
                <span className="block text-sm text-muted">{a.notes}</span>
              </span>
            </label>
            {on && <div className="ml-7"><ParamEditor algo={a} values={draft.params[a.key] ?? {}} onChange={(k, v) => setParam(a.key, k, v)} />
              <p className="text-xs text-muted mt-2">{deep ? "Used when tuning is off, and as the base when tuning is on." : "Fixed values used when tuning is off, and as the base when tuning is on."} Search space when tuning: {Object.entries(a.random_space).map(([k, v]) => `${k} ${v}`).join("; ")}</p></div>}
          </li>
        );
      })}
    </ul>
  );
}

export default function ModelLab({ draft, setDraft }: { draft: Draft; setDraft: (d: Draft) => void }) {
  const [cat, setCat] = useState<Catalog | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { api3.catalog().then(setCat).catch((e) => setErr(e.message)); }, []);
  if (err) return <p role="alert" className="text-danger">{err}</p>;
  if (!cat) return <p className="text-muted">Loading…</p>;

  const toggle = (k: string) => setDraft({ ...draft, models: draft.models.includes(k) ? draft.models.filter((m) => m !== k) : [...draft.models, k] });
  const setParam = (model: string, k: string, v: unknown) => {
    const algo = [...cat.algorithms, ...cat.deep, ...(cat.anomaly ?? [])].find((a) => a.key === model)!;
    const cur = { ...(draft.params[model] ?? {}) };
    if (show(v) === show(algo.defaults[k])) delete cur[k]; else cur[k] = v;
    setDraft({ ...draft, params: { ...draft.params, [model]: cur } });
  };
  const setPre = (p: Record<string, unknown>) => setDraft({ ...draft, pre: { ...draft.pre, ...p } });
  const sel = draft.pre.selection ?? "none";
  const nDeep = draft.models.filter((m) => cat.deep.some((a) => a.key === m)).length;
  const nAnom = draft.models.filter((m) => (cat.anomaly ?? []).some((a) => a.key === m)).length;

  return (
    <div className="max-w-5xl">
      <h1 className="font-display text-3xl font-bold">Model Laboratory</h1>
      <p className="mt-2 text-muted max-w-2xl">Choose which algorithms to compare and how features and class imbalance are handled. Every selected model, traditional or deep, receives byte-identical train/validation/test matrices, so differences come from the model alone. Datasets, data budget, tuning and run settings are on the next page.</p>

      <section className="mt-6">
        <h2 className="font-display text-xl font-bold">Traditional algorithms ({draft.models.length - nDeep - nAnom} selected)</h2>
        <AlgoList algos={cat.algorithms} draft={draft} toggle={toggle} setParam={setParam} />
      </section>

      <section className="mt-8">
        <h2 className="font-display text-xl font-bold">Deep-learning architectures ({nDeep} selected)</h2>
        {!cat.deep_available ? <p role="alert" className="mt-2 text-sm border-l-4 border-danger pl-3">{cat.deep_note} Install PyTorch (see requirements.txt) and restart the server.</p> : (<>
          <p className="text-sm text-muted mt-1 max-w-2xl">Available compute: <b>{cat.devices.join(", ")}</b>{cat.devices.includes("cuda") ? " (a GPU is used automatically when device is auto)" : " (no GPU found; training uses the CPU)"}. Early stopping, learning-rate scheduling and a resumable checkpoint after every epoch are always on. An interrupted run can be resumed from the Training Monitor.</p>
          <AlgoList algos={cat.deep} draft={draft} toggle={toggle} setParam={setParam} deep />
        </>)}
      </section>

      {cat.anomaly && cat.anomaly.length > 0 && (
        <section className="mt-8">
          <h2 className="font-display text-xl font-bold">Anomaly detectors ({nAnom} selected)</h2>
          <p className="text-sm text-muted mt-1 max-w-2xl">Trained on benign traffic only and never shown an attack label, so they can flag attacks no model has seen. Their alarm threshold is set so that about 1% of benign validation flows are flagged. Binary task only.</p>
          <AlgoList algos={cat.anomaly} draft={draft} toggle={toggle} setParam={setParam} />
        </section>
      )}

      <section className="mt-8 grid sm:grid-cols-2 gap-6 max-w-2xl">
        <div>
          <h2 className="font-display text-xl font-bold">Feature selection</h2>
          <select value={sel} onChange={(e) => setPre({ selection: e.target.value })} className="mt-2 w-full border border-rule bg-paper px-2 py-1.5 text-sm">{SELECTION.map((o) => <option key={o}>{o}</option>)}</select>
          {["variance", "mutual_info", "rfe", "pca"].includes(sel) && (
            <label className="block text-sm mt-2">{sel === "pca" ? "Components (blank = 95% variance)" : "Features to keep"}
              <input type="number" value={draft.pre.n_features ?? ""} onChange={(e) => setPre({ n_features: e.target.value === "" ? null : Number(e.target.value) })} className="mt-1 w-full border border-rule bg-paper px-2 py-1.5" /></label>)}
          <p className="text-xs text-muted mt-1">Fitted on the training split only. Applies to every model family.</p>
        </div>
        <div>
          <h2 className="font-display text-xl font-bold">Imbalance handling</h2>
          <select value={draft.pre.imbalance ?? "class_weight"} onChange={(e) => setPre({ imbalance: e.target.value })} className="mt-2 w-full border border-rule bg-paper px-2 py-1.5 text-sm">{IMBALANCE.map((o) => <option key={o}>{o}</option>)}</select>
          <p className="text-xs text-muted mt-1">Applied to training data only. With class weights, deep models use a weighted loss. SMOTE and random oversampling are refused when they would exceed the row limit.</p>
        </div>
      </section>
      <a href="#config" className="inline-block mt-8 bg-signal text-white px-4 py-2 text-sm font-medium">Next: configure the experiment</a>
    </div>
  );
}
