import { useCallback, useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ACTIVE, api3, pctF, secs, type ExperimentRow } from "../api";
import Detail from "../components/ExperimentDetail";

const PALETTE = ["#0a7c86", "#c77a00", "#12232b", "#b3362b", "#6a5acd", "#2e8b57"];

/** Overlay validation curves of completed deep models so convergence speed and stability can be compared directly. */
function ConvergenceCompare({ rows }: { rows: ExperimentRow[] }) {
  const picks = rows.filter((r) => r.status === "completed" && r.family === "deep" && r.model !== "autoencoder").slice(0, 6);
  const key = picks.map((p) => p.id).join(",");
  const [series, setSeries] = useState<{ name: string; hist: { epoch: number; val_loss: number; val_f1: number | null }[]; best: number | undefined }[]>([]);
  useEffect(() => {
    let stop = false;
    Promise.all(picks.map((p) => api3.get(p.id))).then((ds) => { if (!stop) setSeries(ds.map((d, i) => ({ name: `${d.model}${picks.filter((x) => x.model === d.model).length > 1 ? ` #${i + 1}` : ""}`, hist: d.metrics.history ?? [], best: d.metrics.convergence?.best_epoch }))); }).catch(() => undefined);
    return () => { stop = true; };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  if (series.length < 2) return null;
  const maxE = Math.max(...series.map((s) => s.hist.length));
  const mk = (f: "val_loss" | "val_f1") => Array.from({ length: maxE }, (_, i) => Object.fromEntries([["epoch", i + 1], ...series.map((s) => [s.name, s.hist[i]?.[f] ?? null])]));
  const chart = (title: string, f: "val_loss" | "val_f1", log?: boolean) => (
    <div><h4 className="font-medium text-sm">{title}</h4><div style={{ height: 230 }}><ResponsiveContainer><LineChart data={mk(f)} margin={{ left: 0, right: 12, top: 6 }}>
      <CartesianGrid stroke="#c5ced5" /><XAxis dataKey="epoch" tick={{ fontSize: 11 }} /><YAxis scale={log ? "log" : "auto"} domain={["auto", "auto"]} tick={{ fontSize: 11 }} width={48} tickFormatter={(v) => v.toFixed(2)} /><Tooltip formatter={(v: number) => v.toFixed(4)} /><Legend wrapperStyle={{ fontSize: 12 }} />
      {series.map((s, i) => <Line key={s.name} type="monotone" dataKey={s.name} stroke={PALETTE[i % PALETTE.length]} dot={false} strokeWidth={2} isAnimationActive={false} connectNulls />)}
    </LineChart></ResponsiveContainer></div></div>);
  return (
    <section className="mt-10"><h3 className="font-display text-lg font-bold">Training convergence comparison (deep models)</h3>
      <p className="text-sm text-muted max-w-2xl">Validation curves of the {series.length} most recent supervised deep runs. Runs stop at different epochs because of early stopping. The autoencoder is excluded: its reconstruction loss is not on the same scale.</p>
      <div className="grid lg:grid-cols-2 gap-6 mt-2">{chart("Validation loss (log scale)", "val_loss", true)}{chart("Validation F1", "val_f1")}</div></section>);
}

const BADGE: Record<string, string> = { queued: "text-muted", running: "text-signal", completed: "text-ink", failed: "text-danger", cancelled: "text-alert", interrupted: "text-alert" };
type SortKey = "f1" | "fpr" | "tpr1" | "tpr01" | "train" | "lat" | "size";

export default function TrainingMonitor() {
  const [rows, setRows] = useState<ExperimentRow[] | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [sort, setSort] = useState<{ k: SortKey; dir: 1 | -1 }>({ k: "f1", dir: -1 });
  const [err, setErr] = useState<string | null>(null);
  const load = useCallback(() => api3.list().then((r) => { setRows(r); setErr(null); setSel((c) => (c && r.some((x) => x.id === c) ? c : r[0]?.id ?? null)); }).catch((e) => setErr(e.message)), []);
  const anyActive = rows?.some((r) => ACTIVE.includes(r.status)) ?? false;
  useEffect(() => { load(); const t = setInterval(load, anyActive ? 2000 : 8000); return () => clearInterval(t); }, [load, anyActive]);

  const val = (r: ExperimentRow, k: SortKey): number => {
    const s = r.summary;
    const v = { f1: r.headline.f1, fpr: r.headline.fpr, tpr1: s?.tpr_at_1pct_fpr, tpr01: s?.["tpr_at_0.1pct_fpr"], train: s?.train_s, lat: s?.latency_ms_single, size: s?.size_mb }[k];
    return v ?? (sort.dir === -1 ? -Infinity : Infinity);
  };
  const done = (rows ?? []).filter((r) => r.status === "completed").sort((a, b) => (val(a, sort.k) - val(b, sort.k)) * sort.dir);
  const th = (k: SortKey, label: string) => <th className="font-medium text-right cursor-pointer select-none px-1" onClick={() => setSort((s) => ({ k, dir: s.k === k ? (-s.dir as 1 | -1) : -1 }))} aria-sort={sort.k === k ? (sort.dir === -1 ? "descending" : "ascending") : "none"}>{label}{sort.k === k ? (sort.dir === -1 ? " ↓" : " ↑") : ""}</th>;
  const chart = done.map((r) => ({ name: `${r.model}${r.summary?.task === "multiclass" ? " (mc)" : ""}`, fpr: (r.headline.fpr ?? 0) * 100 }));

  return (
    <div className="max-w-6xl">
      <h1 className="font-display text-3xl font-bold">Training Monitor</h1>
      <p className="mt-2 text-muted max-w-2xl">Experiments run in the background, so you can leave this page. Progress, logs and results are saved in the project folder and survive a server restart. Cancelling stops at the next safe point; a single model fit that is already running finishes first.</p>
      {err && <p role="alert" className="text-danger mt-2 text-sm">{err}</p>}

      {rows && rows.length === 0 && <p className="mt-6 text-muted">No experiments yet. Pick models in the <a href="#lab" className="underline">Model Laboratory</a>, then configure and run them.</p>}
      {rows && rows.length > 0 && (
        <div className="mt-6 grid gap-8 lg:grid-cols-[22rem_1fr]">
          <ul className="border-y border-rule divide-y divide-rule self-start max-h-[70vh] overflow-auto">
            {rows.map((r) => (
              <li key={r.id}><button onClick={() => setSel(r.id)} aria-pressed={sel === r.id} className={`w-full text-left px-2 py-2 text-sm border-l-4 ${sel === r.id ? "bg-paper border-signal" : "border-transparent"}`}>
                <div className="flex justify-between gap-2"><span className="font-medium truncate">{r.model}{r.parent_id ? " ↻" : ""}</span><span className={`text-xs ${BADGE[r.status] ?? ""}`}>{r.status}</span></div>
                <div className="text-xs text-muted truncate">{r.name}</div>
                {ACTIVE.includes(r.status) ? <div className="mt-1"><div className="h-1.5 bg-rule"><div className="h-1.5 bg-signal" style={{ width: `${r.progress * 100}%` }} /></div><div className="text-[11px] text-muted mt-0.5 truncate">{r.stage}</div></div>
                  : <div className="text-xs num text-muted">{r.status === "completed" ? `F1 ${r.headline.f1?.toFixed(4)} · FPR ${pctF(r.headline.fpr, 3)} · ${secs(r.duration_s)}` : r.error ? r.error.slice(0, 60) : r.stage}</div>}
              </button></li>))}
          </ul>
          <div className="min-w-0">{sel && <Detail id={sel} onChanged={load} />}</div>
        </div>
      )}

      {done.length > 0 && (
        <section className="mt-12">
          <h2 className="font-display text-2xl font-bold">Initial benchmark</h2>
          <p className="text-sm text-muted max-w-2xl">Completed experiments side by side. Click a column to sort. Compare like with like: check the task and the row counts in each experiment before drawing conclusions. <a href="#benchmark" className="underline text-signal">Compare paired runs by seed</a>.</p>
          <div className="overflow-x-auto mt-2"><table className="w-full text-sm">
            <thead><tr className="text-left text-muted border-b border-rule"><th className="py-1.5 font-medium">Model</th><th className="font-medium">Task</th>{th("f1", "F1")}{th("fpr", "FPR")}{th("tpr1", "TPR @1% FPR")}{th("tpr01", "TPR @0.1% FPR")}{th("train", "Train")}{th("lat", "ms/sample")}{th("size", "Size MB")}<th className="font-medium text-right px-1">Epochs</th></tr></thead>
            <tbody>{done.map((r) => (<tr key={r.id} onClick={() => setSel(r.id)} className="border-b border-rule cursor-pointer hover:bg-paper">
              <td className="py-1.5">{r.model}{r.family === "deep" && <span className="ml-1 text-[11px] text-signal">deep</span>}</td><td className="text-muted">{r.summary?.task}</td><td className="num text-right">{r.headline.f1?.toFixed(4)}</td><td className="num text-right">{pctF(r.headline.fpr, 3)}</td>
              <td className="num text-right">{pctF(r.summary?.tpr_at_1pct_fpr, 1)}</td><td className="num text-right">{pctF(r.summary?.["tpr_at_0.1pct_fpr"], 1)}</td>
              <td className="num text-right">{secs(r.summary?.train_s)}</td><td className="num text-right">{r.summary?.latency_ms_single?.toFixed(3)}</td><td className="num text-right">{r.summary?.size_mb?.toFixed(1)}</td><td className="num text-right">{r.summary?.epochs_run ? `${r.summary.epochs_run} (best ${r.summary.best_epoch})` : "–"}</td></tr>))}</tbody>
          </table></div>
          <ConvergenceCompare rows={rows ?? []} />
          <h3 className="font-display text-lg font-bold mt-10">False-positive rate by experiment (lower is better)</h3>
          <div style={{ height: 220 }}><ResponsiveContainer><BarChart data={chart} margin={{ left: 0, right: 10 }}><CartesianGrid vertical={false} stroke="#c5ced5" /><XAxis dataKey="name" tick={{ fontSize: 11 }} /><YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => `${v}%`} /><Tooltip formatter={(v: number) => `${v.toFixed(3)}%`} /><Bar dataKey="fpr" fill="#c77a00" isAnimationActive={false} /></BarChart></ResponsiveContainer></div>
        </section>
      )}
    </div>
  );
}
