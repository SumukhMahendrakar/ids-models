import { HybridDetail } from "../pages/HybridLab";
import { useEffect, useRef, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis, Bar, BarChart } from "recharts";
import { ACTIVE, api3, fmtInt, pctF, secs, type EpochMetrics, type ExperimentDetail, type LogLine } from "../api";

const Tile = ({ k, v, sub }: { k: string; v: string; sub?: string }) => <div className="py-2 pr-4"><div className="text-xs text-muted">{k}</div><div className="font-display text-2xl font-bold num">{v}</div>{sub && <div className="text-[11px] text-muted">{sub}</div>}</div>;

function useLogs(id: string, active: boolean): LogLine[] {
  const [lines, setLines] = useState<LogLine[]>([]);
  const next = useRef(0);
  useEffect(() => { setLines([]); next.current = 0; }, [id]);
  useEffect(() => {
    let stop = false;
    const tick = () => api3.logs(id, next.current).then((r) => { if (!stop && r.lines.length) { next.current = r.next; setLines((l) => [...l, ...r.lines]); } }).catch(() => undefined);
    tick();
    const t = active ? setInterval(tick, 2000) : undefined;
    return () => { stop = true; if (t) clearInterval(t); };
  }, [id, active]);
  return lines;
}

function LogView({ lines }: { lines: LogLine[] }) {
  return (
    <div className="max-h-56 overflow-auto border border-rule bg-paper p-2 text-xs font-mono leading-relaxed">
      {lines.length === 0 ? <span className="text-muted">No log lines yet.</span> : lines.map((l, i) => (
        <div key={i} className={l.level === "ERROR" ? "text-danger" : l.level === "WARNING" ? "text-alert" : ""}><span className="text-muted">{l.ts.slice(11, 19)}</span> {l.level.padEnd(7)} {l.msg}</div>))}
    </div>
  );
}

function LineBox({ title, note, data, lines, bestEpoch, log, fmt }: { title: string; note?: string; data: Record<string, number | null>[]; lines: { key: string; color: string; name: string }[]; bestEpoch?: number; log?: boolean; fmt?: (v: number) => string }) {
  return (
    <div><h4 className="font-medium text-sm">{title}</h4>
      <div style={{ height: 190 }}><ResponsiveContainer><LineChart data={data} margin={{ left: 0, right: 12, top: 6 }}>
        <CartesianGrid stroke="#c5ced5" /><XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
        <YAxis scale={log ? "log" : "auto"} domain={log ? ["auto", "auto"] : ["auto", "auto"]} tick={{ fontSize: 11 }} tickFormatter={fmt} width={52} />
        <Tooltip formatter={(v: number) => (fmt ? fmt(v) : v.toFixed(5))} labelFormatter={(v) => `epoch ${v}`} />
        {bestEpoch ? <ReferenceLine x={bestEpoch} stroke="#c77a00" strokeDasharray="4 3" /> : null}
        {lines.map((l) => <Line key={l.key} type="monotone" dataKey={l.key} name={l.name} stroke={l.color} dot={data.length < 25} strokeWidth={2} isAnimationActive={false} connectNulls />)}
      </LineChart></ResponsiveContainer></div>
      {note && <p className="text-[11px] text-muted">{note}</p>}</div>
  );
}

function Curves({ hist, conv, running }: { hist: EpochMetrics[]; conv?: ExperimentDetail["metrics"]["convergence"]; running: boolean }) {
  if (hist.length === 0) return <p className="text-sm text-muted">Waiting for the first epoch to finish.</p>;
  const data = hist.map((h) => ({ epoch: h.epoch, train: h.train_loss, val: h.val_loss, f1: h.val_f1, lr: h.lr }));
  const best = conv?.best_epoch ?? hist.reduce((b, h) => (h.val_loss < hist[b].val_loss ? hist.indexOf(h) : b), 0) + 1;
  const hasF1 = hist.some((h) => h.val_f1 !== null);
  return (
    <div className="space-y-3">
      <div className="grid lg:grid-cols-3 gap-6">
        <LineBox title="Loss" data={data} bestEpoch={best} lines={[{ key: "train", color: "#0a7c86", name: "train" }, { key: "val", color: "#c77a00", name: "validation" }]} note={`Dashed line = best epoch (${best}). A widening gap means over-fitting.`} />
        {hasF1 ? <LineBox title="Validation F1" data={data} bestEpoch={best} lines={[{ key: "f1", color: "#0a7c86", name: "val F1" }]} fmt={(v) => v.toFixed(3)} /> : <div className="text-sm text-muted self-center">Unsupervised model: no label-based validation metric during training.</div>}
        <LineBox title="Learning rate" data={data} log lines={[{ key: "lr", color: "#12232b", name: "lr" }]} fmt={(v) => v.toExponential(0)} note="Steps down when the scheduler sees no improvement." />
      </div>
      {conv && !running && (
        <p className="text-sm">Trained <b className="num">{conv.epochs_run}</b> of {conv.max_epochs} epochs{conv.stopped_early ? ", stopped early (no further validation improvement)" : ""}; the weights from epoch <b className="num">{conv.best_epoch}</b> (validation loss {conv.best_val_loss.toFixed(5)}) are the ones evaluated below.
          {conv.resumed_from_epoch ? ` Resumed from the checkpoint after epoch ${conv.resumed_from_epoch}.` : ""}</p>)}
    </div>
  );
}

function Confusion({ m }: { m: NonNullable<ExperimentDetail["metrics"]["multiclass"]> }) {
  const max = Math.max(...m.confusion_matrix.flat(), 1);
  return (
    <div className="overflow-auto">
      <table className="text-xs"><thead><tr><th className="p-1 text-left text-muted">true ↓ / predicted →</th>{m.classes.map((c) => <th key={c} className="p-1 font-medium">{c.slice(0, 10)}</th>)}</tr></thead>
        <tbody>{m.confusion_matrix.map((row, i) => (
          <tr key={i}><td className="p-1 text-muted">{m.classes[i]}</td>{row.map((v, j) => <td key={j} title={`${m.classes[i]} → ${m.classes[j]}: ${v}`} className="num text-center p-1 w-14" style={{ background: v ? `rgba(${i === j ? "10,124,134" : "199,122,0"},${0.15 + 0.7 * (v / max)})` : "transparent" }}>{v || ""}</td>)}</tr>))}</tbody></table>
    </div>
  );
}

const m0 = (e: ExperimentDetail) => e.metrics.convergence;

export default function Detail({ id, onChanged }: { id: string; onChanged: () => void }) {
  const [e, setE] = useState<ExperimentDetail | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    let stop = false;
    const load = () => api3.get(id).then((x) => { if (!stop) setE(x); }).catch((x) => setErr(x.message));
    setE(null); setErr(null); load();
    const t = setInterval(load, 2000);
    return () => { stop = true; clearInterval(t); };
  }, [id]);
  const lines = useLogs(id, e ? ACTIVE.includes(e.status) : true);
  if (err) return <p role="alert" className="text-danger">{err}</p>;
  if (!e) return <p className="text-muted">Loading…</p>;

  if (e.type === "hybrid") return <div className="space-y-4"><h2 className="font-semibold">{e.name} · seed {e.seed}</h2>
    <HybridDetail key={e.id} e={e} /></div>;
  const active = ACTIVE.includes(e.status);
  const isDeep = e.family === "deep";
  const live = lines.filter((l) => l.epoch_metrics).map((l) => l.epoch_metrics as EpochMetrics);
  const hist = e.metrics.history ?? live;
  const m = e.metrics, t = m.timing, mi = m.model_info, fx = m.fixed_fpr ?? {};
  const roc = (m.curves?.roc?.fpr ?? []).map((x, i) => ({ fpr: x, tpr: m.curves!.roc!.tpr[i] })).filter((p) => p.fpr > 0);
  const cats = Object.entries(m.per_category ?? {}).map(([name, v]) => ({ name, rate: v.flagged_rate, n: v.n }));
  const act = async (fn: () => Promise<unknown>) => { try { await fn(); onChanged(); } catch (x) { alert((x as Error).message); } };

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div><h2 className="font-display text-2xl font-bold">{e.name}</h2>
          <p className="text-sm text-muted num">{e.status} · {e.config.preprocessing.task} · seed {e.seed} · {e.meta.dataset?.name} v{e.meta.dataset?.version}{e.parent_id ? " · reproduction" : ""}</p></div>
        <div className="flex gap-4 text-sm">
          {active && <button onClick={() => act(() => api3.cancel(e.id))} className="text-danger underline">Cancel</button>}
          {e.resumable && <button onClick={() => act(() => api3.resume(e.id))} className="text-signal font-medium underline">Resume from checkpoint</button>}
          {!active && <button onClick={() => act(() => api3.reproduce(e.id))} className="underline">Reproduce</button>}
          <a href={`/api/experiments/${e.id}/export`} className="underline">Export JSON</a>
          {!active && <button onClick={() => confirm("Delete this experiment and its model file?") && act(() => api3.remove(e.id))} className="text-danger underline">Delete</button>}
        </div>
      </header>

      {active && (<div><div className="flex justify-between text-sm"><span>{e.stage}</span><span className="num">{(e.progress * 100).toFixed(0)}%</span></div>
        <div className="h-2 bg-rule mt-1"><div className="h-2 bg-signal transition-all" style={{ width: `${e.progress * 100}%` }} /></div></div>)}
      {e.error && <pre role="alert" className="text-sm text-danger whitespace-pre-wrap border-l-4 border-danger pl-3">{e.error}</pre>}

      {isDeep && (e.status === "completed" || hist.length > 0) && <section><h3 className="font-display text-lg font-bold">Training curves {active && <span className="text-sm font-normal text-muted">(live)</span>}</h3><Curves hist={hist} conv={m0(e)} running={active} /></section>}
      {e.resumable && <p className="text-sm border-l-4 border-signal pl-3">This run stopped before finishing, but the checkpoint after the last completed epoch is saved. Resuming continues from there with the same configuration.</p>}
      <section><h3 className="font-display text-lg font-bold">Log</h3><LogView lines={lines} /></section>

      {e.status === "completed" && (<>
        <section>
          <h3 className="font-display text-lg font-bold">Test-set results {e.config.preprocessing.task === "multiclass" && <span className="text-sm font-normal text-muted">(Benign vs any attack; per-class below)</span>}</h3>
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-5 border-y border-rule">
            <Tile k="Accuracy" v={pctF(e.headline.accuracy)} /><Tile k="Precision" v={pctF(e.headline.precision)} /><Tile k="Recall (TPR)" v={pctF(e.headline.recall)} />
            <Tile k="F1" v={e.headline.f1?.toFixed(4) ?? "–"} /><Tile k="False-positive rate" v={pctF(e.headline.fpr, 3)} sub={`${fmtInt(m.fp ?? 0)} false alarms in ${fmtInt((m.fp ?? 0) + (m.tn ?? 0))} benign`} />
            <Tile k="ROC-AUC" v={e.headline.roc_auc?.toFixed(4) ?? "–"} /><Tile k="PR-AUC" v={e.headline.pr_auc?.toFixed(4) ?? "–"} /><Tile k="Specificity" v={pctF(e.headline.specificity)} />
            <Tile k="False-negative rate" v={pctF(e.headline.fnr)} />{m.multiclass && <Tile k="Macro F1" v={m.multiclass.macro_f1.toFixed(4)} />}
          </div>
        </section>

        <section>
          <h3 className="font-display text-lg font-bold">Detection at fixed false-positive rates</h3>
          <table className="w-full text-sm mt-1"><thead><tr className="text-left text-muted border-b border-rule"><th className="py-1.5 font-medium">Target FPR</th><th className="font-medium text-right">Test detection rate</th><th className="font-medium text-right">Test FPR</th><th className="font-medium text-right">Val threshold</th><th className="font-medium pl-4">Status</th></tr></thead>
            <tbody>{Object.entries(fx).map(([k, f]) => (
              <tr key={k} className="border-b border-rule"><td className="py-1.5 num">{pctF(+k, 1)}</td><td className="num text-right">{pctF(f.test_tpr)}</td><td className="num text-right">{pctF(f.test_fpr, 3)}</td><td className="num text-right">{f.threshold === null ? "–" : f.threshold.toPrecision(4)}</td>
                <td className={`pl-4 ${f.reliable ? "text-signal" : "text-alert"}`}>{f.reliable ? "reliable" : f.reason ?? "not reliable"}</td></tr>))}</tbody></table>
          <p className="text-xs text-muted mt-1">Thresholds are chosen on the validation split; the test split only reports their effect.</p>
        </section>

        <div className="grid lg:grid-cols-2 gap-8">
          <section><h3 className="font-display text-lg font-bold">ROC curve (log false-positive axis)</h3>
            {roc.length > 2 ? <div style={{ height: 230 }}><ResponsiveContainer><LineChart data={roc} margin={{ left: 0, right: 12, top: 8 }}>
              <CartesianGrid stroke="#c5ced5" /><XAxis dataKey="fpr" type="number" scale="log" domain={[1e-4, 1]} allowDataOverflow tick={{ fontSize: 11 }} tickFormatter={(v) => `${(v * 100).toPrecision(2)}%`} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} /><Tooltip formatter={(v: number) => v.toFixed(4)} labelFormatter={(v) => `FPR ${(+v * 100).toFixed(3)}%`} />
              <ReferenceLine x={0.001} stroke="#c77a00" strokeDasharray="4 3" /><ReferenceLine x={0.01} stroke="#c77a00" strokeDasharray="4 3" />
              <Line type="stepAfter" dataKey="tpr" stroke="#0a7c86" dot={false} strokeWidth={2} isAnimationActive={false} /></LineChart></ResponsiveContainer></div> : <p className="text-sm text-muted">Not available.</p>}
            <p className="text-xs text-muted">Dashed lines mark 0.1% and 1% FPR.</p></section>
          <section><h3 className="font-display text-lg font-bold">Flagged rate by category</h3>
            <div style={{ height: Math.max(160, cats.length * 26 + 40) }}><ResponsiveContainer><BarChart data={cats} layout="vertical" margin={{ left: 10, right: 20 }}>
              <CartesianGrid horizontal={false} stroke="#c5ced5" /><XAxis type="number" domain={[0, 1]} tick={{ fontSize: 11 }} tickFormatter={(v) => `${v * 100}%`} /><YAxis type="category" dataKey="name" width={110} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v: number, _n, p) => [`${(v * 100).toFixed(2)}% of ${fmtInt(p.payload.n)} rows`, "flagged"]} /><Bar dataKey="rate" fill="#0a7c86" isAnimationActive={false} /></BarChart></ResponsiveContainer></div>
            <p className="text-xs text-muted">For Benign this is the false-positive rate; for attacks it is the detection rate.</p></section>
        </div>

        {m.multiclass && <section><h3 className="font-display text-lg font-bold">Multiclass confusion matrix</h3><Confusion m={m.multiclass} />
          <p className="text-xs text-muted mt-1">Accuracy {pctF(m.multiclass.accuracy)}, macro F1 {m.multiclass.macro_f1.toFixed(4)} (unweighted mean over classes), weighted F1 {m.multiclass.weighted_f1.toFixed(4)}.</p></section>}

        {t && mi && (<section>
          <h3 className="font-display text-lg font-bold">Computational cost and scale handling</h3>
          <div className="grid grid-cols-2 sm:grid-cols-4 border-y border-rule">
            <Tile k="Training time" v={secs(t.train_s)} sub={t.tuning_s ? `+ ${secs(t.tuning_s)} tuning` : undefined} /><Tile k="Latency per sample" v={`${t.latency_ms_single.toFixed(3)} ms`} sub={`batch ${t.latency_ms_batch.toFixed(4)} ms`} />
            <Tile k="Throughput" v={`${fmtInt(Math.round(t.throughput_samples_per_s))}/s`} /><Tile k="Peak RAM (process)" v={`${(t.peak_rss_mb / 1000).toFixed(2)} GB`} sub={`model file ${mi.size_mb.toFixed(1)} MB`} />
          </div>
          <ul className="text-sm mt-2 space-y-1">
            <li>Trained on <b className="num">{fmtInt(mi.train_rows_used)}</b> of {fmtInt(mi.train_rows_total)} training rows{mi.train_cap ? ` (cap ${fmtInt(mi.train_cap)} for this algorithm)` : " (full split)"}{mi.unsupervised ? ", benign rows only" : ""}.</li>
            {isDeep && <li><b className="num">{fmtInt(mi.n_parameters ?? 0)}</b> parameters on <b>{mi.device}</b>; one epoch = {mi.rows_per_epoch ? `a rotating sample of ${fmtInt(mi.rows_per_epoch)} rows` : "the whole training split"} ({t.avg_epoch_s}s on average); feature layout: {mi.feature_order}{t.gpu_peak_mb ? `; GPU peak ${t.gpu_peak_mb} MB` : ""}.</li>}
            {mi.threshold_rule && <li>Anomaly threshold {mi.threshold?.toPrecision(4)} = {mi.threshold_rule}.</li>}
            <li>Scored on <b className="num">{fmtInt(mi.eval_rows.test)}</b> of {fmtInt(mi.eval_rows.test_total)} test rows{mi.eval_rows.eval_cap ? ` (cap ${fmtInt(mi.eval_rows.eval_cap)})` : ""}.</li>
            <li className="text-muted">{mi.scale_notes}</li>
            <li className="text-muted">Prepared data {e.meta.prepared_from_cache ? "loaded from the shared cache (identical matrices to the other models in this comparison)" : "built for this run and cached for the next ones"}. {e.meta.hardware && `Machine: ${e.meta.hardware.cpu_logical} logical CPUs, ${e.meta.hardware.ram_gb} GB RAM.`}</li>
          </ul>
        </section>)}

        {m.tuning && (<section>
          <h3 className="font-display text-lg font-bold">Hyperparameter search</h3>
          <p className="text-sm">{m.tuning.method} search, {m.tuning.n_candidates} candidates{m.tuning.cv ? ` × ${m.tuning.cv}-fold CV` : ""} on {fmtInt(m.tuning.tuning_rows)} training rows, scored by {m.tuning.scoring}; best CV score <b className="num">{m.tuning.best_cv_score.toFixed(4)}</b>{m.tuning.from_cache ? " (loaded from tuning cache)" : ` in ${secs(m.tuning.wall_time_s)}`}.</p>
          {m.tuning.notes.map((n) => <p key={n} className="text-sm text-alert">{n}</p>)}
          <p className="text-sm mt-1">Chosen: <span className="num">{JSON.stringify(m.tuning.best_params)}</span></p>
        </section>)}
        {mi && <section><h3 className="font-display text-lg font-bold">Final model parameters</h3><p className="text-xs num leading-relaxed">{JSON.stringify(mi.params)}</p></section>}
      </>)}
    </div>
  );
}
