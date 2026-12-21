import { useEffect, useState } from "react";
import { api, api3, site, type Catalog, type DatasetSummary, type Group, type RunRequest } from "../api";
import { Card, Empty, ErrorNote, Loading, Segmented, useData } from "../components/ui";
import { CrossTable, LoacoMatrix } from "./DetailedResults";

/** Phase 5: launch and inspect leave-one-attack-out and cross-dataset runs. */
export default function ZeroDayLab() {
  const groups = useData(site.groups);
  const [open, setOpen] = useState<string | null>(null);
  const [g, setG] = useState<Group | null>(null);
  const [gErr, setGErr] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    let live = true, t: number | undefined;
    const load = () => site.group(open).then((x) => { if (!live) return; setG(x); setGErr(null);
      if (Object.values(x.cells).some((r) => Object.values(r).some((c) => c.status === "queued" || c.status === "running"))) t = window.setTimeout(load, 5000);
    }).catch((e: Error) => live && setGErr(e.message));
    load();
    return () => { live = false; clearTimeout(t); };
  }, [open]);
  useEffect(() => { if (!open && groups.data?.length) setOpen((groups.data.find((x) => x.completed > 0) ?? groups.data[0]).group_id); }, [groups.data, open]);

  return (
    <div className="space-y-8 max-w-6xl">
      <header>
        <h1 className="text-3xl font-semibold">Zero-day lab</h1>
        <p className="mt-2 text-muted max-w-3xl">Test detectors on attacks they have never seen: withhold attack categories from training (leave-one-attack-out), or train on one dataset and test on another (cross-dataset). Runs queue behind any experiment already training.</p>
      </header>

      <section>
        <h2 className="text-xl font-semibold mb-3">Batches</h2>
        {groups.error ? <ErrorNote error={groups.error} retry={groups.retry} /> : !groups.data ? <Loading /> : !groups.data.length ? <Empty>No zero-day batches yet. Start one below.</Empty> : (
          <div className="grid md:grid-cols-[18rem_1fr] gap-5 items-start">
            <ul className="space-y-2">
              {groups.data.map((x) => (
                <li key={x.group_id}>
                  <button onClick={() => { setOpen(x.group_id); setG(null); }} aria-pressed={open === x.group_id}
                    className={`card w-full text-left p-3 ${open === x.group_id ? "border-signal" : "hover:border-bar"}`}>
                    <span className="block font-medium text-sm">{x.label ?? x.group_id}</span>
                    <span className="block text-xs text-muted mt-1">{x.type === "loaco" ? "Leave-one-attack-out" : "Cross-dataset"} · {x.completed}/{x.n} done{x.active ? ` · ${x.active} queued or running` : ""}</span>
                    <span className="block h-1 bg-faint rounded mt-2 overflow-hidden"><span className="block h-full bg-signal" style={{ width: `${(100 * x.completed) / x.n}%` }} /></span>
                  </button>
                </li>
              ))}
            </ul>
            <div className="min-w-0">
              {gErr ? <ErrorNote error={gErr} /> : !g ? <Loading /> : g.type === "loaco" ? <LoacoMatrix g={g} /> : <CrossTable g={g} />}
            </div>
          </div>
        )}
      </section>

      <Launcher onStarted={() => { groups.retry(); setOpen(null); }} />
    </div>
  );
}

function Launcher({ onStarted }: { onStarted: () => void }) {
  const ds = useData(api.datasets);
  const cat = useData(api3.catalog);
  const [kind, setKind] = useState<"loaco" | "cross">("loaco");
  const [a, setA] = useState<number | null>(null);
  const [b, setB] = useState<number | null>(null);
  const [models, setModels] = useState<string[]>(["random_forest", "xgboost", "isolation_forest"]);
  const [budget, setBudget] = useState<number | null>(200000);
  const [cats, setCats] = useState<string[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const categories = useData(() => (a ? site.categories(a) : Promise.resolve(null)), [a]);

  useEffect(() => { if (ds.data?.length && a === null) setA(ds.data[0].id); }, [ds.data, a]);
  useEffect(() => { setCats(categories.data ? categories.data.categories.filter((c) => !c.rare).map((c) => c.name) : null); }, [categories.data]);

  if (ds.error || cat.error) return <ErrorNote error={(ds.error ?? cat.error)!} />;
  if (!ds.data || !cat.data) return <Loading />;
  const c: Catalog = cat.data, dss: DatasetSummary[] = ds.data;
  const algos = [...c.algorithms, ...(c.deep_available ? c.deep : []), ...(c.anomaly ?? [])];
  const cross = dss.filter((d) => ["cic_ids2017", "unsw_nb15"].includes(d.family));

  const submit = () => {
    if (!a || !models.length) return;
    const base: RunRequest = {
      dataset_id: a, models, params: {}, no_caps: false, fixed_fpr_targets: [0.001, 0.01],
      preprocessing: { task: "binary", seed: 42, max_rows: budget, scaler: "standard", imbalance: "class_weight", selection: "none" },
      tuning: { method: "none", n_iter: 8, cv: 3, scoring: "f1", tuning_rows: 100000, trial_epochs: 3 },
    };
    setBusy(true); setMsg(null);
    const p = kind === "loaco" ? site.loaco({ ...base, folds: (cats ?? []).map((x) => [x]) })
      : site.cross({ ...base, test_dataset_id: b!, both_directions: true });
    p.then((r) => { setMsg({ ok: true, text: `Queued ${r.experiments.length} runs.` }); onStarted(); })
      .catch((e: Error) => setMsg({ ok: false, text: e.message }))
      .finally(() => setBusy(false));
  };
  const ready = !!a && models.length > 0 && (kind === "loaco" ? !!cats?.length : !!b && b !== a);

  return (
    <Card>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-xl font-semibold">Start a batch</h2>
        <Segmented label="Experiment type" value={kind} onChange={setKind} options={[{ value: "loaco", label: "Leave-one-attack-out" }, { value: "cross", label: "Cross-dataset" }]} />
      </div>
      <div className="mt-5 grid md:grid-cols-3 gap-5 text-sm">
        <div className="space-y-3">
          <label className="block"><span className="text-muted">{kind === "loaco" ? "Dataset" : "Train on"}</span>
            <select className="field mt-1 w-full" value={a ?? ""} onChange={(e) => setA(+e.target.value)}>{(kind === "loaco" ? dss : cross).map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</select></label>
          {kind === "cross" && <label className="block"><span className="text-muted">Test on (also run in reverse)</span>
            <select className="field mt-1 w-full" value={b ?? ""} onChange={(e) => setB(+e.target.value)}><option value="" disabled>Choose…</option>{cross.filter((d) => d.id !== a).map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</select></label>}
          <label className="block"><span className="text-muted">Row budget</span>
            <select className="field mt-1 w-full" value={budget ?? ""} onChange={(e) => setBudget(e.target.value ? +e.target.value : null)}>
              {c.data_budgets.map((x) => <option key={x.key} value={x.max_rows ?? ""}>{x.label}</option>)}</select></label>
          <p className="text-xs text-muted">Binary task, seed 42, no tuning (so every fold costs the same). Settings are stored with each run.</p>
        </div>
        <fieldset>
          <legend className="text-muted">Models ({models.length})</legend>
          <div className="mt-1 max-h-64 overflow-y-auto space-y-1 pr-2">
            {algos.map((m) => (
              <label key={m.key} className="flex gap-2 items-center"><input type="checkbox" checked={models.includes(m.key)} onChange={() => setModels(models.includes(m.key) ? models.filter((x) => x !== m.key) : [...models, m.key])} />{m.display}</label>
            ))}
          </div>
        </fieldset>
        {kind === "loaco" ? (
          <fieldset>
            <legend className="text-muted">Withhold, one per run ({cats?.length ?? 0})</legend>
            {categories.error ? <p className="text-danger mt-1">{categories.error}</p> : !categories.data ? <Loading /> : (
              <div className="mt-1 space-y-1">
                {categories.data.categories.map((x) => (
                  <label key={x.name} className="flex gap-2 items-center"><input type="checkbox" checked={!!cats?.includes(x.name)} onChange={() => setCats(cats?.includes(x.name) ? cats.filter((y) => y !== x.name) : [...(cats ?? []), x.name])} />
                    {x.name} <span className="text-muted num">({x.rows.toLocaleString()})</span>{x.rare && <span className="text-xs text-alert">few rows</span>}</label>
                ))}
              </div>
            )}
          </fieldset>
        ) : <p className="text-muted">Only the features both datasets can compute are used, and nothing is fitted on the test dataset.</p>}
      </div>
      <div className="mt-5 flex items-center gap-4">
        <button className="btn btn-primary" disabled={!ready || busy} onClick={submit}>{busy ? "Queuing…" : `Queue ${kind === "loaco" ? models.length * (cats?.length ?? 0) : models.length * 2} runs`}</button>
        {msg && <p role="status" className={msg.ok ? "text-ok" : "text-danger"}>{msg.text}</p>}
      </div>
    </Card>
  );
}
