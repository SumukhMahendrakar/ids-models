import { useState } from "react";
import { api3, fmtInt, pctF, research, type ExperimentDetail, type HybridIndex } from "../api";
import { short } from "../insights";
import { Card, Empty, ErrorNote, Loading, PageHeader, SectionTitle, Segmented, useData } from "../components/ui";

function split(row: HybridIndex) {
  if (row.protocol === "loaco") return "Withhold " + row.withheld;
  if (row.protocol === "cross_dataset") return "Transfer to " + row.target;
  return "Closed set";
}

export default function HybridLab() {
  const { data, error, retry } = useData(research.hybrids);
  const [id, select] = useState("");
  if (error) return <ErrorNote error={error} retry={retry} />;
  if (!data) return <Loading what="Loading hybrid evaluations" />;
  const baseline = (dataset?: string) => data.find(r => r.protocol === "closed_set" && (!dataset || r.dataset === dataset))
    ?? data.find(r => !dataset || r.dataset === dataset);
  const selected = data.find(r => r.id === id) ?? baseline();
  const datasets = [...new Set(data.map(r => r.dataset))];
  return <div className="space-y-6">
    <PageHeader title="Hybrid detector" intro="Compare four ways to combine a classifier and an anomaly detector with each detector alone. All six use the same test flows." />
    {selected ? <>
      <div className="flex flex-wrap gap-4">
        <label className="text-sm max-w-full">Training dataset
          <select className="field block mt-1 max-w-full" value={selected.dataset}
            onChange={e => select(baseline(e.target.value)!.id)}>
            {datasets.map(d => <option key={d}>{d}</option>)}
          </select>
        </label>
        <label className="text-sm max-w-full">Test split
          <select className="field block mt-1 max-w-full" value={selected.id} onChange={e => select(e.target.value)}>
            {data.filter(r => r.dataset === selected.dataset).map(r =>
              <option key={r.id} value={r.id}>{split(r)} · seed {r.seed}</option>)}
          </select>
        </label>
      </div>
      <Selected key={selected.id} id={selected.id} />
    </> : <Empty>No completed hybrid evaluations. Run backend/scripts/run_hybrid.py on the training machine.</Empty>}
  </div>;
}

function Selected({ id }: { id: string }) {
  const { data, error, retry } = useData(() => api3.get(id), [id]);
  if (error) return <ErrorNote error={error} retry={retry} />;
  return data ? <HybridDetail e={data} /> : <Loading />;
}

const budgets = [
  { value: "0.01", label: "1%" }, { value: "0.001", label: "0.1%" },
  { value: "uncalibrated", label: "Uncalibrated" },
];

export function HybridDetail({ e }: { e: ExperimentDetail }) {
  const [budget, setBudget] = useState("0.01");
  const [strategy, choose] = useState("rule_based");
  const { variants, latency, pairs, headline_variant } = e.metrics;
  const { supervised, anomaly, withheld_categories } = e.config;
  if (!variants || !supervised || !anomaly) return <Empty>Hybrid details unavailable for this record.</Empty>;
  const sup = short(supervised.model), ano = short(anomaly.model);
  const labels: Record<string, string> = {
    rule_based: "Rule-based", escalation: "Confidence escalation", override: "Anomaly override",
    weighted: "Weighted score", supervised_only: sup + " alone", anomaly_only: ano + " alone",
  };
  const current = variants[strategy + "@" + budget];
  const withheld = withheld_categories ?? [];
  return <div className="space-y-6">
    <Card>
      <div className="flex flex-wrap gap-x-6 justify-between items-baseline">
        <h2 className="text-xl font-semibold">{sup} + {ano}</h2>
        <a href={"/api/experiments/" + e.id + "/export"} className="text-sm text-signal underline">Export JSON</a>
      </div>
      <p className="text-sm text-muted mt-2">Closed-set validation selected the classifier by F1 and the anomaly detector by ROC-AUC.
        Calibration splits the false-alarm budget evenly between them. Test rates can exceed that budget.</p>
      <div className="my-4 flex flex-wrap items-center gap-3 text-sm">
        Validation budget
        <Segmented label="Validation false-alarm budget" options={budgets} value={budget} onChange={setBudget} />
      </div>
      {current?.reason && <p className="text-sm mb-3 text-alert" role="status">{current.reason}</p>}
      <div className="overflow-auto">
        <table className="research-table">
          <thead><tr><th>Detector</th><th>Val FPR</th><th>Test FPR</th><th>Precision</th><th>Recall</th><th>F1</th>
            {withheld.length > 0 && <><th>Known recall</th><th>Unseen recall</th></>}</tr></thead>
          <tbody>{Object.entries(labels).map(([key, label]) => {
            const v = variants[key + "@" + budget];
            return v && <tr key={key} className={strategy === key ? "bg-signal-soft" : ""}>
              <td><button className="underline underline-offset-4 text-signal" aria-pressed={key === strategy}
                onClick={() => choose(key)}>{label}</button></td>
              <td>{pctF(v.val_fpr, 3)}</td><td>{pctF(v.test.fpr, 3)}</td><td>{pctF(v.test.precision)}</td>
              <td>{pctF(v.test.recall)}</td><td>{pctF(v.test.f1)}</td>
              {withheld.length > 0 && <><td>{pctF(v.unseen?.known_attack_recall)}</td><td>{pctF(v.unseen?.unseen_detection_rate)}</td></>}
            </tr>;
          })}</tbody>
        </table>
      </div>
      <p className="mt-3 text-sm text-muted"><span className="lg:hidden">Scroll across for more metrics. </span>Select a detector to inspect its decisions below. FPR is the share of benign flows flagged.</p>
    </Card>
    {current && <section aria-live="polite">
      <SectionTitle title={labels[strategy] + " decisions"} note="Suspicious and unknown flows count as alerts for scoring. They need review before anyone can confirm an attack." />
      <div className="overflow-auto">
        <table className="research-table">
          <thead><tr><th>True category</th><th>Benign</th><th>Malicious</th><th>Suspicious</th><th>Unknown</th></tr></thead>
          <tbody>{Object.entries(current.states_by_category).map(([name, r]) =>
            <tr key={name} className={withheld.includes(name) ? "bg-signal-soft" : ""}>
              <td>{name}{withheld.includes(name) && " (withheld)"}</td><td>{fmtInt(r.benign)}</td>
              <td>{fmtInt(r.malicious)}</td><td>{fmtInt(r.suspicious)}</td><td>{fmtInt(r.unknown)}</td>
            </tr>)}</tbody>
        </table>
      </div>
    </section>}
    {latency && <section>
      <SectionTitle title="Batch latency · rule-based at 1%" note={"The saved evaluation timed both models and fusion across " +
        fmtInt(latency.rows) + " test flows. Per-flow time is a batch average."} />
      <p className="num"><strong>{latency.us_per_row.toFixed(3)} µs per flow</strong> · {latency.total_s.toFixed(4)} s total
        {latency.rows_per_s != null && " · " + fmtInt(Math.round(latency.rows_per_s)) + " flows/s"}</p>
      <p className="text-sm text-muted num mt-1">{sup} {(latency.supervised_s * 1000).toFixed(2)} ms · {ano} ({latency.device}) {(latency.anomaly_s * 1000).toFixed(2)} ms · Fusion {(latency.fusion_s * 1000).toFixed(2)} ms</p>
    </section>}
    {pairs && headline_variant && <details className="border-t border-rule py-4">
      <summary className="cursor-pointer font-medium text-signal">All {Object.keys(pairs).length} model pairs · rule-based at 1%</summary>
      <div className="overflow-auto mt-3"><table className="research-table">
        <thead><tr><th>Pair</th><th>Test FPR</th><th>Recall</th><th>F1</th>{withheld.length > 0 && <th>Unseen recall</th>}</tr></thead>
        <tbody>{Object.entries(pairs).map(([name, records]) => {
          const v = records[headline_variant];
          return v && <tr key={name}><td>{name.split("+").map(k => short(k)).join(" + ")}</td>
            <td>{pctF(v.test.fpr, 3)}</td><td>{pctF(v.test.recall)}</td><td>{pctF(v.test.f1)}</td>
            {withheld.length > 0 && <td>{pctF(v.unseen_detection_rate)}</td>}</tr>;
        })}</tbody>
      </table></div>
    </details>}
  </div>;
}
