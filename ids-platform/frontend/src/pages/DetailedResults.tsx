import { useMemo, useState } from "react";
import { FAMILY_LABEL, fmtInt, pct1, secs, site, type Group, type ModelRow } from "../api";
import { Card, Empty, ErrorNote, Loading, PageHeader, SectionTitle, Segmented, useData } from "../components/ui";
import { short } from "../insights";

type View = "detection" | "alarms" | "cost";
interface Col { key: string; label: string; hint: string; get: (m: ModelRow) => number | null; fmt: (v: number | null) => string; low?: boolean }

const f3 = (v: number | null) => (v === null ? "–" : v.toFixed(3));
const COLS: Record<View, Col[]> = {
  detection: [
    { key: "f1", label: "F1", hint: "balance of precision and recall", get: (m) => m.f1, fmt: f3 },
    { key: "precision", label: "Precision", hint: "alarms that were real attacks", get: (m) => m.precision, fmt: pct1 },
    { key: "recall", label: "Recall", hint: "attacks that were caught", get: (m) => m.recall, fmt: pct1 },
    { key: "accuracy", label: "Accuracy", hint: "all flows judged correctly", get: (m) => m.accuracy, fmt: pct1 },
    { key: "roc_auc", label: "ROC-AUC", hint: "ranking quality over all thresholds", get: (m) => m.roc_auc, fmt: f3 },
    { key: "pr_auc", label: "PR-AUC", hint: "precision-recall area", get: (m) => m.pr_auc, fmt: f3 },
  ],
  alarms: [
    { key: "fpr", label: "FPR (default)", hint: "normal flows flagged at the model's default threshold", get: (m) => m.fpr, fmt: (v) => (v === null ? "–" : `${(v * 100).toFixed(2)}%`), low: true },
    { key: "tpr1", label: "Recall @ 1% FPR", hint: "attacks caught when the threshold allows 1% false alarms", get: (m) => m.tpr_at_1pct_fpr, fmt: pct1 },
    { key: "fpr1", label: "Actual FPR (1%)", hint: "false-alarm rate that threshold gave on the test set", get: (m) => m.fpr_at_1pct_target, fmt: (v) => (v === null ? "–" : `${(v * 100).toFixed(2)}%`), low: true },
    { key: "tpr01", label: "Recall @ 0.1% FPR", hint: "attacks caught at 1 false alarm per 1,000 normal flows", get: (m) => m["tpr_at_0.1pct_fpr"], fmt: pct1 },
    { key: "fpr01", label: "Actual FPR (0.1%)", hint: "false-alarm rate that threshold gave on the test set", get: (m) => m["fpr_at_0.1pct_target"], fmt: (v) => (v === null ? "–" : `${(v * 100).toFixed(3)}%`), low: true },
  ],
  cost: [
    { key: "train_s", label: "Training", hint: "fit time on the final training set (tuning excluded)", get: (m) => m.train_s, fmt: (v) => secs(v), low: true },
    { key: "tuning_s", label: "Tuning", hint: "hyperparameter search time", get: (m) => m.tuning_s, fmt: (v) => secs(v), low: true },
    { key: "lat", label: "Latency", hint: "time to score one flow", get: (m) => m.latency_ms_single, fmt: (v) => (v === null ? "–" : `${v.toFixed(2)} ms`), low: true },
    { key: "thr", label: "Throughput", hint: "flows scored per second in batches", get: (m) => m.throughput, fmt: (v) => (v === null ? "–" : `${fmtInt(Math.round(v))}/s`) },
    { key: "size", label: "Model size", hint: "saved model file", get: (m) => m.size_mb, fmt: (v) => (v === null ? "–" : `${v.toFixed(2)} MB`), low: true },
  ],
};

export default function DetailedResults() {
  const { data: r, error, retry } = useData(site.results);
  const [dsId, setDsId] = useState<number | null>(null);
  const [fam, setFam] = useState("all");
  const [view, setView] = useState<View>("detection");
  const [sort, setSort] = useState<{ key: string; desc: boolean }>({ key: "f1", desc: true });

  const d = r ? r.datasets.find((x) => x.dataset_id === dsId) ?? r.datasets[0] : undefined;
  const cols = COLS[view];
  const sortCol = [...COLS.detection, ...COLS.alarms, ...COLS.cost].find((c) => c.key === sort.key)!;
  const rows = useMemo(() => {
    if (!d) return [];
    const xs = d.models.filter((m) => fam === "all" || m.family === fam);
    return [...xs].sort((a, b) => {
      const va = sortCol.get(a), vb = sortCol.get(b);
      if (va === null) return 1; if (vb === null) return -1;
      return sort.desc ? vb - va : va - vb;
    });
  }, [d, fam, sort, sortCol]);

  if (error) return <ErrorNote error={error} retry={retry} />;
  if (!r) return <Loading what="Loading results" />;
  if (!d) return <><PageHeader title="Detailed results" /><div className="mt-6"><Empty>No finished experiments yet.</Empty></div></>;
  const bestOf = (c: Col) => {
    const vals = rows.map(c.get).filter((v): v is number => v !== null);
    return vals.length ? (c.low ? Math.min(...vals) : Math.max(...vals)) : null;
  };

  return (
    <div className="space-y-10">
      <PageHeader eyebrow="Detailed results" title="Every metric, every model"
        intro={<>Test-set numbers for the baseline runs on <b>{d.name}</b>{d.row_budget ? <> (class-aware sample of {fmtInt(d.row_budget)} rows)</> : null}, seed {d.seed}. Click a column to sort; the best value in each column is highlighted.</>} />

      <div className="flex flex-wrap gap-3 items-center">
        {r.datasets.length > 1 && <select aria-label="Dataset" className="field" value={d.dataset_id} onChange={(e) => setDsId(+e.target.value)}>{r.datasets.map((x) => <option key={x.dataset_id} value={x.dataset_id}>{x.name}</option>)}</select>}
        <select aria-label="Model family" className="field" value={fam} onChange={(e) => setFam(e.target.value)}>
          <option value="all">All families</option>{Object.entries(FAMILY_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
        <Segmented label="Columns" value={view} onChange={(v) => { setView(v); setSort({ key: COLS[v][0].key, desc: !COLS[v][0].low }); }}
          options={[{ value: "detection", label: "Detection" }, { value: "alarms", label: "False alarms" }, { value: "cost", label: "Speed & size" }]} />
      </div>

      <Card className="!p-0 overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="bg-faint text-left">
            <tr>
              <th scope="col" className="px-4 py-3 font-medium">Model</th>
              <th scope="col" className="px-4 py-3 font-medium">Family</th>
              {cols.map((c) => (
                <th key={c.key} scope="col" className="px-4 py-3 font-medium text-right" aria-sort={sort.key === c.key ? (sort.desc ? "descending" : "ascending") : "none"}>
                  <button className="hover:text-signal" title={c.hint} onClick={() => setSort({ key: c.key, desc: sort.key === c.key ? !sort.desc : !c.low })}>
                    {c.label}{sort.key === c.key ? (sort.desc ? " ↓" : " ↑") : ""}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-rule">
            {rows.map((m) => (
              <tr key={m.key}>
                <th scope="row" className="px-4 py-2.5 text-left font-medium" title={m.display}>{short(m.key, m.display)}</th>
                <td className="px-4 py-2.5 text-muted">{FAMILY_LABEL[m.family] ?? m.family}</td>
                {cols.map((c) => {
                  const v = c.get(m), top = v !== null && v === bestOf(c);
                  return <td key={c.key} className={`px-4 py-2.5 text-right num ${top ? "text-signal font-semibold" : ""}`}>{c.fmt(v)}</td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
      <p className="-mt-7 text-xs text-muted">Hover a column name for its meaning. “–” means not measured (e.g. no threshold reaches the target on validation data). Test set: {d.models[0]?.test_rows ? fmtInt(d.models[0].test_rows) : "–"} flows.</p>

      <section>
        <SectionTitle title="Never-seen attack types, per type" note="Share of the hidden attack type that each model still flags, at its default threshold. Each column is a separate training run with that type removed." />
        {d.loaco ? <LoacoMatrix g={d.loaco} /> : <Empty>Still training.</Empty>}
      </section>

      <section>
        <SectionTitle title="Cross-dataset" note="F1, recall and false-alarm rate on the other dataset, next to the same model's F1 on its own test set." />
        {r.cross ? <CrossTable g={r.cross} /> : <Empty>Cross-dataset runs are still training.</Empty>}
      </section>
    </div>
  );
}

export function LoacoMatrix({ g }: { g: Group }) {
  return (
    <Card className="!p-0 overflow-x-auto">
      <table className="w-full text-sm">
        <thead className="bg-faint">
          <tr>
            <th scope="col" className="px-3 py-3 text-left font-medium">Model</th>
            {g.columns.map((c) => <th key={c} scope="col" className="px-3 py-3 font-medium text-right">{c}</th>)}
            <th scope="col" className="px-3 py-3 font-medium text-right">Average</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-rule">
          {[...g.models].sort((a, b) => (g.mean_unseen_detection_rate?.[b] ?? -1) - (g.mean_unseen_detection_rate?.[a] ?? -1)).map((k) => (
            <tr key={k}>
              <th scope="row" className="px-3 py-2 text-left font-medium whitespace-nowrap">{short(k)}</th>
              {g.columns.map((c) => {
                const cell = g.cells[k]?.[c], v = cell?.unseen_detection_rate ?? null;
                return (
                  <td key={c} className="px-3 py-2 text-right num" style={v !== null ? { background: `rgba(11,111,122,${0.06 + 0.5 * v})`, color: v > 0.6 ? "#fff" : undefined } : undefined}
                      title={cell ? `${c}: ${v === null ? cell.status : `${(v * 100).toFixed(1)}% of ${fmtInt(cell.n_unseen ?? 0)} unseen flows`}${cell.high_variance ? " (few rows: high variance)" : ""}` : "not run"}>
                    {v === null ? <span className="text-muted">{cell?.status === "completed" ? "–" : "…"}</span> : `${(v * 100).toFixed(0)}%`}{cell?.high_variance ? "*" : ""}
                  </td>
                );
              })}
              <td className="px-3 py-2 text-right num font-semibold">{pct1(g.mean_unseen_detection_rate?.[k] ?? null)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="px-3 py-2 text-xs text-muted border-t border-rule">* fewer than 30 unseen flows: treat as indicative. “…” still training.</p>
    </Card>
  );
}

export function CrossTable({ g }: { g: Group }) {
  return (
    <Card className="!p-0 overflow-x-auto">
      <table className="w-full text-sm">
        <thead className="bg-faint">
          <tr>
            <th scope="col" className="px-3 py-3 text-left font-medium">Model</th>
            {g.columns.map((c) => <th key={c} scope="col" colSpan={4} className="px-3 py-3 font-medium text-center border-l border-rule">{g.column_labels?.[c] ?? c}</th>)}
          </tr>
          <tr className="text-xs text-muted">
            <th />
            {g.columns.map((c) => ["Own F1", "Other F1", "Other recall", "Other FPR"].map((h, i) => <th key={c + h} scope="col" className={`px-3 pb-2 text-right font-normal ${i === 0 ? "border-l border-rule" : ""}`}>{h}</th>))}
          </tr>
        </thead>
        <tbody className="divide-y divide-rule">
          {g.models.map((k) => (
            <tr key={k}>
              <th scope="row" className="px-3 py-2 text-left font-medium whitespace-nowrap">{short(k)}</th>
              {g.columns.map((c) => {
                const x = g.cells[k]?.[c], done = x?.status === "completed";
                const v = [x?.in_dataset?.f1, x?.cross_dataset?.f1, x?.cross_dataset?.recall, x?.cross_dataset?.fpr];
                return v.map((n, i) => <td key={c + i} className={`px-3 py-2 text-right num ${i === 0 ? "border-l border-rule text-muted" : ""}`}>{!done ? <span className="text-muted">…</span> : i === 0 || i === 1 ? f3(n ?? null) : pct1(n ?? null)}</td>);
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}
