import { useState } from "react";
import { fmtInt, research } from "../api";
import { Card, Empty, ErrorNote, Loading, PageHeader, useData } from "../components/ui";

const labels: Record<string, string> = {
  closed_set: "Closed set, including repeats", loaco: "Leave one category out",
  ablation: "Feature ablation runs", cross_dataset: "Cross-dataset transfer", hybrid: "Hybrid evaluations",
};

export default function Reports() {
  const { data, error, retry } = useData(research.reports);
  const [kind, select] = useState("");
  if (error) return <ErrorNote error={error} retry={retry} />;
  if (!data) return <Loading />;
  const total = Object.values(data).reduce((a, b) => a + b, 0);
  const query = kind ? "?kind=" + kind : "";
  return <div className="space-y-6">
    <PageHeader title="Results exports" intro="Download the completed evaluations in the project folder. Each record keeps its seed, test protocol and operating point." />
    {total ? <Card className="max-w-3xl">
      <fieldset>
        <legend className="text-lg font-semibold mb-3">Include in the export</legend>
        {["", ...Object.keys(labels).filter(k => data[k])].map(k =>
          <label key={k} className="flex items-center gap-3 border-b border-rule py-3 cursor-pointer">
            <input type="radio" className="accent-signal" name="scope" checked={kind === k} onChange={() => select(k)} />
            <span className="flex-1">{labels[k] ?? "All completed records"}</span>
            <span className="num text-muted">{fmtInt(k ? data[k] : total)}</span>
          </label>)}
      </fieldset>
      <div className="flex flex-wrap gap-3 mt-6">
        <a className="btn btn-primary" download href={"/api/research/reports/csv" + query}>Download CSV</a>
        <a className="btn btn-quiet" download href={"/api/research/reports/pdf" + query}>Download PDF</a>
      </div>
      <p className="text-sm text-muted mt-4">The CSV includes full experiment IDs and unrounded metrics. The PDF groups results by protocol and shows rates as percentages.</p>
    </Card> : <Empty>No completed evaluations to export.</Empty>}
    <section className="max-w-3xl space-y-2 text-muted">
      <h2 className="text-lg text-ink font-semibold">Reading the results</h2>
      <p>Transfer scores describe the target dataset. Unseen recall covers only categories withheld from training. Missing values appear as blanks in CSV and dashes in PDF.</p>
      <p>Feature ablation runs use the default threshold. Open <a className="underline text-signal" href="#benchmark">Benchmarking</a> and choose Ablations for the calibrated results and paired tests.</p>
      <p>Hybrid rows use the saved headline variant and reuse two trained models. Explore other operating points in the <a className="text-signal underline" href="#hybrid">Hybrid detector</a>.</p>
    </section>
  </div>;
}
