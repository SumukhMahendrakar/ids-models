import { useState } from "react";
import { pctF, research, type AblationCell, type AblationTest } from "../api";
import { Card, Empty, ErrorNote, Loading, SectionTitle, Segmented, useData } from "../components/ui";
import { short } from "../insights";

const features: Record<string, string> = {
  none: "All features", variance: "Variance", correlation: "Correlation",
  mutual_info: "Mutual information", rfe: "Recursive elimination", pca: "PCA",
};
const points = [
  { value: "default", label: "Default" }, { value: "0.01", label: "1% FPR" }, { value: "0.001", label: "0.1% FPR" },
];
const pp = (x: number) => (x > 0 ? "+" : "") + (x * 100).toFixed(3);

export default function Ablations({ dataset }: { dataset: number }) {
  const { data, error, retry } = useData(research.ablations);
  const [model, setModel] = useState("xgboost");
  const [point, setPoint] = useState("default");
  const [feature, choose] = useState("none");
  if (error) return <ErrorNote error={error} retry={retry} />;
  if (!data) return <Loading what="Loading ablations" />;
  const studies = data.studies.filter(d => d.dataset_id === dataset);
  const study = studies.find(s => s.model === model) ?? studies[0];
  if (!study) return <Empty>No complete matched ablation runs are available for this dataset.</Empty>;
  const selected = study.cells.filter(row => row.point === point);
  const base = selected.find(r => r.selection === "none")!;
  const tests = data.tests.filter(t => t.dataset_id === dataset && t.model === study.model);
  return <>
    <div className="flex items-center flex-wrap gap-4">
      <Segmented label="Ablation model" value={study.model} onChange={setModel}
        options={studies.map(d => ({ value: d.model, label: short(d.model) }))} />
      <Segmented label="Decision threshold" value={point} onChange={setPoint} options={points} />
    </div>
    <Card>
      <SectionTitle title="What changes when we reduce the inputs?" note={<>Mean test results across {study.seeds.length} matched seeds ({study.seeds.join(", ")}).
        Each model keeps the settings chosen with all features. The F1 difference is measured in percentage points against all features at the selected operating point.</>} />
      <div className="overflow-auto">
        <table className="research-table">
          <thead><tr><th>Method</th><th>Mean inputs</th><th>F1</th><th>F1 change (pp)</th><th>Recall</th><th>Test FPR</th></tr></thead>
          <tbody>{selected.map(r => <tr key={r.selection} className={feature === r.selection ? "bg-signal-soft" : ""}>
            <td><button className="text-signal underline underline-offset-4" aria-pressed={feature === r.selection}
              onClick={() => choose(r.selection)}>{features[r.selection]}</button></td>
            <td>{Number(r.n_features.toFixed(1))}</td><td>{pctF(r.f1, 3)}</td>
            <td>{r.selection === "none" ? "–" : pp(r.f1 - base.f1)}</td>
            <td>{pctF(r.recall, 3)}</td><td>{pctF(r.fpr, 3)}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <p className="text-sm text-muted mt-3">Select a method to inspect its thresholds below. PCA counts components. Correlation removes redundant columns, so its input count can vary.</p>
    </Card>
    <Calibration cells={study.cells.filter(r => r.selection === feature)} point={point} />
    <details className="border-t border-rule py-4">
      <summary className="cursor-pointer text-signal font-medium">Paired tests for {short(study.model)}</summary>
      <Tests rows={tests} />
    </details>
    <div className="flex gap-3 flex-wrap">
      <a download href="/api/research/ablations/observations" className="btn btn-primary">All seed results (CSV)</a>
      <a download href="/api/research/ablations/tests" className="btn btn-quiet">All paired tests (CSV)</a>
    </div>
  </>;
}

function Calibration({ cells, point }: { cells: AblationCell[]; point: string }) {
  return <section aria-live="polite">
    <SectionTitle title={"Threshold calibration · " + features[cells[0].selection]}
      note="All three rules use the same model scores. The default flags scores at or above 0.5. The other thresholds target a validation false-alarm budget. Actual test rates can differ." />
    <div className="overflow-auto">
      <table className="research-table">
        <thead><tr><th>Rule</th><th>Validation FPR</th><th>Test FPR</th><th>Recall</th><th>F1</th><th>F1 SD</th></tr></thead>
        <tbody>{cells.map(r => <tr key={r.point} className={point === r.point ? "bg-signal-soft" : ""}>
          <td>{points.find(p => p.value === r.point)?.label}</td>
          <td>{pctF(r.val_fpr, 4)}</td><td>{pctF(r.fpr, 4)}</td><td>{pctF(r.recall, 3)}</td>
          <td>{pctF(r.f1, 3)}</td><td>{pctF(r.f1_sd, 3)}</td>
        </tr>)}</tbody>
      </table>
    </div>
  </section>;
}

function Tests({ rows }: { rows: AblationTest[] }) {
  return <>
    <p className="my-3 text-sm text-muted">Each comparison uses the default threshold and all features as its reference.
      Feature tests change only the inputs. Calibration tests change only the threshold. Holm adjustment applies separately
      to each family across both models and datasets. The same flow may recur across seeds. Treat small differences as exploratory.</p>
    <div className="overflow-auto">
      <table className="research-table">
        <thead><tr><th>Change</th><th>Metric</th><th>Pairs</th><th>Mean change (pp)</th><th>Wilcoxon p</th><th>Holm p</th></tr></thead>
        <tbody>{rows.map(t => <tr key={t.selection + t.operating_point + t.metric}>
          <td>{t.family === "features" ? features[t.selection] : points.find(p => p.value === t.operating_point)?.label}</td>
          <td>{t.metric === "recall" ? "Recall" : t.metric.toUpperCase()}</td><td>{t.n}</td>
          <td>{t.mean_delta == null ? "–" : pp(t.mean_delta)}</td><td>{t.p?.toFixed(4) ?? "–"}</td>
          <td>{t.p_holm?.toFixed(4) ?? "–"}</td>
        </tr>)}</tbody>
      </table>
    </div>
  </>;
}
