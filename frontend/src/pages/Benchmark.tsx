import Ablations from "./Ablations";
import { useState } from "react";
import { fmtInt, pctF, research, type Comparison, type Metric } from "../api";
import { Card, Empty, ErrorNote, Loading, PageHeader, SectionTitle, Segmented, useData } from "../components/ui";

const metrics: { value: Metric; label: string }[] = [
  { value: "f1", label: "F1" }, { value: "fpr", label: "FPR" }, { value: "tpr_1pct", label: "TPR at 1% FPR" },
];
const p = (v: number) => v < 0.0001 ? "<0.0001" : v.toFixed(4);
const names = { a: "XGBoost", b: "LightGBM" };
const sides = ["a", "b"] as const;

export default function Benchmark() {
  const { data, error, retry } = useData(research.benchmark);
  const [id, setId] = useState(0);
  const [view, setView] = useState("seeds");
  const [metric, setMetric] = useState<Metric>("f1");
  if (error) return <ErrorNote error={error} retry={retry} />;
  if (!data) return <Loading />;
  const d = data.find(item => item.dataset_id === id) ?? data[0];
  return <div className="space-y-6">
    <PageHeader title="Benchmarking" intro="Compare the two boosted trees on matched closed-set splits, then examine the effects of feature selection and threshold calibration. We chose these models after reviewing the original scores." />
    {d ? <>
      <div className="flex flex-wrap gap-4 items-center">
        <select aria-label="Dataset" className="field max-w-full" value={d.dataset_id} onChange={e => setId(+e.target.value)}>
          {data.map(item => <option key={item.dataset_id} value={item.dataset_id}>{item.dataset}</option>)}
        </select>
        <Segmented label="Comparison" value={view} onChange={setView}
          options={[{ value: "seeds", label: "Paired seeds" }, { value: "ablations", label: "Ablations" }]} />
      </div>
      {view === "seeds" ? <>
        <Segmented<Metric> label="Test metric" options={metrics} value={metric} onChange={setMetric} />
        <Study data={d} metric={metric} />
      </> : <Ablations dataset={d.dataset_id} />}
    </> : <Empty>No matching closed-set XGBoost and LightGBM runs yet.</Empty>}
  </div>;
}

function Study({ data, metric }: { data: Comparison; metric: Metric }) {
  const stats = data.metrics[metric], test = stats.test;
  const rows = data.rows.filter(r => r.mcnemar);
  return <>
    <Card>
      <SectionTitle title={metrics.find(m => m.value === metric)!.label + " across seeds"}
        note={metric === "tpr_1pct" ? "Test recall at a 1% validation false-alarm budget. Both operating points must be reliable." :
          metric === "fpr" ? "Lower is better. FPR measures the share of benign flows flagged at the default threshold." :
          "Higher is better. F1 balances precision and recall at the default threshold."} />
      <div className="overflow-auto"><table className="research-table">
        <thead><tr><th>Model</th><th>Paired seeds</th><th>Mean</th><th>Sample SD</th><th>95% t-interval</th></tr></thead>
        <tbody>{sides.map(k => {
          const s = stats[k];
          return <tr key={k}><td className="font-medium">{names[k]}</td><td>{s.n}</td><td>{pctF(s.mean, 3)}</td>
            <td>{pctF(s.std, 3)}</td><td>{s.ci95?.map(x => pctF(x, 3)).join(" – ") ?? "–"}</td></tr>;
        })}</tbody>
      </table></div>
      {test ? <div className="mt-4 text-sm num">
        <p>Two-sided Wilcoxon signed-rank test · p {p(test.p)} · <strong>Holm-adjusted p {p(test.p_holm)}</strong> · Rank-biserial correlation {test.rank_biserial.toFixed(3)}</p>
        <p className="mt-2 text-muted">A positive correlation means XGBoost tends to have higher values. Holm correction covers all tested metrics and datasets. {test.note}</p>
      </div> : <p className="mt-3 text-muted">The paired test needs at least two complete pairs.</p>}
      <p className="mt-2 text-sm text-muted">Seeds can share test flows. These intervals and tests describe exploratory comparisons on the same datasets. Small differences may be unstable.</p>
    </Card>
    <section>
      <SectionTitle title="Individual runs" note="Select a score to download its experiment record. Differences are XGBoost minus LightGBM in percentage points." />
      <div className="overflow-auto"><table className="research-table">
        <thead><tr><th>Seed</th><th>XGBoost</th><th>LightGBM</th><th>Difference (pp)</th></tr></thead>
        <tbody>{data.rows.map(r => {
          const a = r.a[metric], b = r.b[metric];
          return <tr key={r.seed}><td>{r.seed}</td>
            {sides.map(k => <td key={k}><a className="text-signal underline underline-offset-4"
              href={"/api/experiments/" + r[k].id + "/export"}>{pctF(r[k][metric], 3)}</a></td>)}
            <td>{a != null && b != null ? ((a - b) * 100).toFixed(3) : "–"}</td></tr>;
        })}</tbody>
      </table></div>
    </section>
    {rows.length > 0 && <section>
      <SectionTitle title="Which model got each flow right?" note="Exact McNemar tests use default predictions for the full test split, independently of the metric above. The odds ratio compares XGBoost-only wins to LightGBM-only wins. Holm correction covers all available dataset and seed pairs." />
      <div className="overflow-auto"><table className="research-table">
        <thead><tr><th>Seed</th><th>Flows</th><th>XGBoost only</th><th>LightGBM only</th><th>Odds ratio</th><th>p</th><th>Holm p</th></tr></thead>
        <tbody>{rows.map(r => {
          const t = r.mcnemar!;
          return <tr key={r.seed}><td>{r.seed}</td><td>{fmtInt(t.n)}</td><td>{fmtInt(t.only_a_correct)}</td>
            <td>{fmtInt(t.only_b_correct)}</td><td>{t.odds_ratio.toFixed(3)}</td><td>{p(t.p)}</td><td>{p(t.p_holm)}</td></tr>;
        })}</tbody>
      </table></div>
    </section>}
  </>;
}
