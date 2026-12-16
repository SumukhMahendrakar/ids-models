import { useEffect, useState } from "react";
import { api, api3, fmtInt, type Catalog, type DatasetSummary, type Estimate } from "../api";
import type { Draft } from "../App";

const TYPES = [["closed_set", "Closed-set evaluation", true, ""], ["loaco", "Leave-one-attack-class-out", false, "in the Zero-day lab"], ["cross", "Cross-dataset evaluation", false, "in the Zero-day lab"], ["hybrid", "Hybrid model evaluation", false, "Phase 6"], ["ablation", "Ablation study", false, "Phase 6"]] as const;

export default function ExperimentConfig({ draft }: { draft: Draft }) {
  const [cat, setCat] = useState<Catalog | null>(null);
  const [ds, setDs] = useState<DatasetSummary[]>([]);
  const [dsId, setDsId] = useState<number | null>(null);
  const [task, setTask] = useState<"binary" | "multiclass">("binary");
  const [budget, setBudget] = useState("quick");
  const [seed, setSeed] = useState(42);
  const [test, setTest] = useState(0.2);
  const [val, setVal] = useState(0.1);
  const [method, setMethod] = useState("random");
  const [nIter, setNIter] = useState(10);
  const [cv, setCv] = useState(3);
  const [scoring, setScoring] = useState("f1");
  const [tuneRows, setTuneRows] = useState(200000);
  const [trialEpochs, setTrialEpochs] = useState(3);
  const [noCaps, setNoCaps] = useState(false);
  const [fpr, setFpr] = useState<number[]>([0.001, 0.01]);
  const [drop, setDrop] = useState(false);
  const [name, setName] = useState("");
  const [est, setEst] = useState<Estimate | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => { api3.catalog().then(setCat).catch((e) => setErr(e.message)); api.datasets().then((l) => { setDs(l); setDsId((c) => c ?? l[0]?.id ?? null); }).catch((e) => setErr(e.message)); }, []);
  const maxRows = cat?.data_budgets.find((b) => b.key === budget)?.max_rows ?? null;
  useEffect(() => { if (dsId !== null) api3.estimate(dsId, maxRows).then(setEst).catch(() => setEst(null)); }, [dsId, maxRows]);
  useEffect(() => { setScoring(task === "binary" ? "f1" : "f1_macro"); }, [task]);

  const d = ds.find((x) => x.id === dsId);
  const deepKeys = new Set(cat?.deep.map((a) => a.key) ?? []);
  const sel = { deep: draft.models.filter((m) => deepKeys.has(m)), ae: draft.models.filter((m) => cat?.deep.find((a) => a.key === m)?.unsupervised) };
  const field = "mt-1 w-full border border-rule bg-paper px-2 py-1.5 text-sm";
  const run = async () => {
    if (dsId === null) return;
    setBusy(true); setErr(null);
    try {
      await api3.run({
        name: name || undefined, dataset_id: dsId, models: draft.models,
        preprocessing: { ...draft.pre, task, max_rows: maxRows, seed, test_size: test, val_size: val, on_unmapped: drop ? "drop" : "error" },
        tuning: { method, n_iter: nIter, cv, scoring, tuning_rows: tuneRows, trial_epochs: trialEpochs }, params: draft.params, no_caps: noCaps, fixed_fpr_targets: fpr,
      });
      location.hash = "monitor";
    } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };

  return (
    <div className="max-w-5xl">
      <h1 className="font-display text-3xl font-bold">Experiment Configuration</h1>
      <p className="mt-2 text-muted max-w-2xl">Everything here is stored with each experiment so it can be reproduced exactly. Experiments run in the background; follow them in the Training Monitor.</p>
      {err && <p role="alert" className="text-danger mt-3 text-sm">{err}</p>}

      <section className="mt-6">
        <h2 className="font-display text-xl font-bold">Experiment type</h2>
        <div className="mt-2 flex flex-wrap gap-x-6 gap-y-1 text-sm">{TYPES.map(([k, l, on, ph]) => <label key={k} className={on ? "" : "text-muted"}><input type="radio" checked={on} disabled={!on} readOnly className="mr-1.5" />{l}{ph && <span className="text-xs"> ({ph})</span>}</label>)}</div>
      </section>

      <section className="mt-6 grid sm:grid-cols-3 gap-4">
        <label className="block text-sm sm:col-span-2">Dataset
          <select value={dsId ?? ""} onChange={(e) => setDsId(+e.target.value)} className={field}>{ds.length === 0 && <option>Upload a dataset first</option>}{ds.map((x) => <option key={x.id} value={x.id}>{x.name} v{x.version} · {fmtInt(x.n_rows)} rows · {x.family}</option>)}</select></label>
        <label className="block text-sm">Task<select value={task} onChange={(e) => setTask(e.target.value as "binary" | "multiclass")} className={field}><option value="binary">binary (Benign / Malicious)</option><option value="multiclass">multiclass (attack categories)</option></select></label>
      </section>

      <section className="mt-6">
        <h2 className="font-display text-xl font-bold">Data budget</h2>
        <div className="mt-2 space-y-1">{cat?.data_budgets.map((b) => (
          <label key={b.key} className="flex gap-2 text-sm"><input type="radio" checked={budget === b.key} onChange={() => setBudget(b.key)} className="mt-1" /><span><b>{b.label}</b> <span className="text-muted">{b.note}</span></span></label>))}</div>
        {sel.ae.length > 0 && task === "multiclass" && <p role="alert" className="mt-2 text-sm border-l-4 border-danger pl-3">The autoencoder is a binary anomaly detector. Set the task to binary or deselect it.</p>}
        {cat && !cat.deep_available && sel.deep.length > 0 && <p role="alert" className="mt-2 text-sm border-l-4 border-danger pl-3">{cat.deep_note}</p>}
        {est && d && (
          <p role="status" className={`mt-2 text-sm border-l-4 pl-3 ${est.fits ? "border-signal" : "border-danger"}`}>
            {fmtInt(est.rows_used)} of {fmtInt(est.rows_total)} rows: estimated peak RAM ≈ <b className="num">{est.estimated_peak_ram_gb} GB</b>; this machine has {est.available_ram_gb} GB free of {est.total_ram_gb} GB.
            {est.fits ? "" : " This may not fit. Choose a smaller budget or close other programs."} <span className="text-muted">{est.note}</span></p>)}
        {est && est.rows_total > 500000 && <p className="text-xs text-muted mt-1">The first run converts the CSV to a Parquet cache (one-off, a few minutes for ~2M rows); later runs load in seconds and reuse the prepared matrices.</p>}
      </section>

      <section className="mt-6 grid sm:grid-cols-4 gap-4">
        <label className="block text-sm">Random seed<input type="number" value={seed} onChange={(e) => setSeed(+e.target.value)} className={field} /></label>
        <label className="block text-sm">Test fraction<input type="number" step={0.05} value={test} onChange={(e) => setTest(+e.target.value)} className={field} /></label>
        <label className="block text-sm">Validation fraction<input type="number" step={0.05} value={val} onChange={(e) => setVal(+e.target.value)} className={field} /></label>
        <label className="block text-sm">Run name (optional)<input value={name} onChange={(e) => setName(e.target.value)} className={field} /></label>
      </section>

      <section className="mt-6">
        <h2 className="font-display text-xl font-bold">Hyperparameter search</h2>
        <p className="text-sm text-muted max-w-2xl">Every model gets the same budget. Search uses stratified cross-validation on a subsample of the <b>training</b> split only; the validation and test splits never influence hyperparameters.</p>
        {sel.deep.length > 0 && <p className="text-sm text-alert mt-1 max-w-2xl">Deep models ({sel.deep.join(", ")}): search is random only. Each trial trains for the number of epochs below on a train-only subsample and is scored on an internal 20% holdout of it (cross-validation is not used for neural networks). Grid search is not available for them.</p>}
        <div className="mt-2 grid sm:grid-cols-6 gap-4">
          <label className="block text-sm">Method<select value={method} onChange={(e) => setMethod(e.target.value)} className={field}>{["none", "random", "grid"].map((m) => <option key={m}>{m}</option>)}</select></label>
          <label className="block text-sm">Candidates (random)<input type="number" disabled={method !== "random"} value={nIter} onChange={(e) => setNIter(+e.target.value)} className={field} /></label>
          <label className="block text-sm">CV folds<input type="number" disabled={method === "none"} value={cv} onChange={(e) => setCv(+e.target.value)} className={field} /></label>
          <label className="block text-sm">Scoring<select disabled={method === "none"} value={scoring} onChange={(e) => setScoring(e.target.value)} className={field}>{(task === "binary" ? cat?.tuning.scoring_binary : cat?.tuning.scoring_multiclass)?.map((s) => <option key={s}>{s}</option>)}</select></label>
          <label className="block text-sm">Tuning rows<input type="number" disabled={method === "none"} value={tuneRows} onChange={(e) => setTuneRows(+e.target.value)} className={field} /></label>
          <label className="block text-sm">Epochs per trial (deep)<input type="number" disabled={method !== "random" || sel.deep.length === 0} value={trialEpochs} onChange={(e) => setTrialEpochs(+e.target.value)} className={field} /></label>
        </div>
      </section>

      <section className="mt-6 text-sm space-y-2">
        <h2 className="font-display text-xl font-bold">Evaluation protocol</h2>
        <div className="flex flex-wrap gap-6">{[[0.001, "0.1% FPR"], [0.01, "1% FPR"]].map(([t, l]) => <label key={String(t)}><input type="checkbox" checked={fpr.includes(t as number)} onChange={(e) => setFpr(e.target.checked ? [...fpr, t as number] : fpr.filter((x) => x !== t))} className="mr-1.5" />Detection rate at {l}</label>)}</div>
        <p className="text-muted max-w-2xl">Thresholds for these operating points are chosen on the validation split and then applied to the untouched test split. If an operating point cannot be estimated reliably it is flagged, not invented.</p>
        <label className="block"><input type="checkbox" checked={noCaps} onChange={(e) => setNoCaps(e.target.checked)} className="mr-1.5" />Ignore scale caps (SVM and KNN on the full split; can take many hours on millions of rows)</label>
        <label className="block"><input type="checkbox" checked={drop} onChange={(e) => setDrop(e.target.checked)} className="mr-1.5" />Drop rows whose label has no explicit mapping (otherwise the run fails and lists them)</label>
      </section>

      <div className="mt-8 border-t border-rule pt-4 flex flex-wrap items-center gap-4">
        <button onClick={run} disabled={busy || dsId === null || draft.models.length === 0} className="bg-signal text-white px-5 py-2 text-sm font-medium disabled:opacity-60">{busy ? "Submitting…" : `Run ${draft.models.length} experiment${draft.models.length === 1 ? "" : "s"}`}</button>
        <span className="text-sm text-muted">Models: {draft.models.join(", ") || "none selected (go back to the Model Laboratory)"} · feature selection {draft.pre.selection ?? "none"} · imbalance {draft.pre.imbalance ?? "class_weight"}</span>
      </div>
    </div>
  );
}
