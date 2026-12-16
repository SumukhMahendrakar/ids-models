import { useState } from "react";
import { pct1, site, type ModelRow } from "../api";
import { HBars, PairBars } from "../components/charts";
import { Card, Empty, ErrorNote, Loading, PageHeader, SectionTitle, Segmented, useData } from "../components/ui";
import { best, short } from "../insights";

const sorted = (rows: ModelRow[], f: (m: ModelRow) => number | null) => [...rows].sort((a, b) => (f(b) ?? -1) - (f(a) ?? -1));

export default function Results() {
  const { data: r, error, retry } = useData(site.results);
  const [dsId, setDsId] = useState<number | null>(null);
  if (error) return <ErrorNote error={error} retry={retry} />;
  if (!r) return <Loading what="Loading results" />;
  if (!r.datasets.length) return <><PageHeader title="Results" /><div className="mt-6"><Empty>No finished experiments yet. Results appear here as soon as the first models finish training.</Empty></div></>;

  const d = r.datasets.find((x) => x.dataset_id === dsId) ?? r.datasets[0];
  const rows = d.models;
  const topF1 = best(rows, (m) => m.f1), top1 = best(rows, (m) => m.tpr_at_1pct_fpr);
  const lowFpr = best(rows.filter((m) => (m.recall ?? 0) >= 0.9), (m) => m.fpr, true);
  const g = d.loaco;
  const means = g?.mean_unseen_detection_rate ?? {};
  const unseenRows = (g?.models ?? []).map((k) => ({ key: k, v: means[k] ?? null })).sort((a, b) => (b.v ?? -1) - (a.v ?? -1));
  const topUnseen = unseenRows.find((x) => x.v !== null);

  return (
    <div className="space-y-10">
      <PageHeader eyebrow="Results" title="How the detectors compare"
        intro="Five questions, one chart each. The best detector in each chart is highlighted; every bar is a model tested on traffic it never trained on." />

      {r.datasets.length > 1 && (
        <Segmented label="Dataset" value={String(d.dataset_id)} onChange={(v) => setDsId(+v)} options={r.datasets.map((x) => ({ value: String(x.dataset_id), label: x.name }))} />
      )}

      <Card>
        <SectionTitle title="1. Overall accuracy (F1 score)" note={<>F1 balances missed attacks against false alarms; 100% is perfect. {topF1 && <><b>{short(topF1.key)}</b> scores highest at <b>{pct1(topF1.f1)}</b>.</>}</>} />
        <HBars label="F1" data={sorted(rows, (m) => m.f1).map((m) => ({ name: short(m.key, m.display), value: m.f1, highlight: m === topF1 }))} />
      </Card>

      <Card>
        <SectionTitle title="2. Attacks caught when false alarms are capped at 1%"
          note={<>A security team can only investigate so many alarms. Here each detector may wrongly flag at most 1 in 100 normal flows. {top1 && <><b>{short(top1.key)}</b> still catches <b>{pct1(top1.tpr_at_1pct_fpr)}</b> of attacks.</>}</>} />
        <HBars label="Attacks caught at 1% false alarms" data={sorted(rows, (m) => m.tpr_at_1pct_fpr).map((m) => ({ name: short(m.key, m.display), value: m.tpr_at_1pct_fpr, highlight: m === top1, note: "no threshold reaches exactly 1% on validation data" }))} />
        {lowFpr && <p className="mt-4 text-sm text-muted">At their default settings, false-alarm rates range from {pct1(best(rows, (m) => m.fpr, true)?.fpr)} to {pct1(best(rows, (m) => m.fpr)?.fpr)}. Among models that catch at least 90% of attacks, the lowest is {short(lowFpr.key)} at {pct1(lowFpr.fpr)}.</p>}
      </Card>

      <Card>
        <SectionTitle title="3. Attack types the detector has never seen"
          note={g ? <>Each attack type was hidden from training in turn ({g.columns.length} runs per model), and we measured how much of it was still caught. Averaged over all hidden types. {topUnseen && <><b>{short(topUnseen.key)}</b> catches <b>{pct1(topUnseen.v)}</b> on average.</>}</> : undefined} />
        {g ? <HBars label="Never-seen attacks caught (average)" data={unseenRows.map((x) => ({ name: short(x.key), value: x.v, highlight: x === topUnseen, note: "still training" }))} />
          : <Empty>Leave-one-attack-out runs for this dataset are still training.</Empty>}
        {g && <p className="mt-3 text-sm text-muted">Per-type numbers are in <a className="text-signal underline" href="#details">Detailed results</a>.</p>}
      </Card>

      <Card>
        <SectionTitle title="4. Moving to a different network" note="Trained on one dataset, tested on the other, using only the measurements both share. A big drop means the detector learned the network rather than the attack." />
        {r.cross ? <CrossChart g={r.cross} /> : <Empty>Cross-dataset runs are queued behind the other experiments and still training.</Empty>}
      </Card>

      <Card>
        <SectionTitle title="5. Our hybrid detector" note={d.hybrid ? <>A supervised model ({short(d.hybrid.supervised)}) and a detector trained only on normal traffic ({short(d.hybrid.anomaly)}) vote together. Every bar has the same 1% false-alarm budget, set on validation data. Hidden attack types, averaged over {d.hybrid.n_folds} runs.</> : undefined} />
        {d.hybrid ? <><HybridChart h={d.hybrid} /><a href="#hybrid" className="inline-block mt-4 text-signal underline">Explore individual splits, thresholds and batch timings</a></> : <Empty>The hybrid has not been evaluated on this dataset yet.</Empty>}
      </Card>
    </div>
  );
}

function CrossChart({ g }: { g: NonNullable<import("../api").SiteResults["cross"]> }) {
  const [dir, setDir] = useState(g.columns[0]);
  const data = g.models.map((k) => {
    const c = g.cells[k]?.[dir];
    return { name: short(k), a: c?.in_dataset?.f1 ?? null, b: c?.cross_dataset?.f1 ?? null };
  }).filter((x) => x.a !== null || x.b !== null);
  return (
    <div>
      {g.columns.length > 1 && <div className="mb-4"><Segmented label="Direction" value={dir} onChange={setDir} options={g.columns.map((c) => ({ value: c, label: g.column_labels?.[c] ?? c }))} /></div>}
      {data.length ? <PairBars data={data} a="F1 on the same dataset" b="F1 on the other dataset" /> : <Empty>No finished runs in this direction yet.</Empty>}
    </div>
  );
}

const VARIANT: Record<string, string> = {
  "supervised_only@0.01": "alone", "anomaly_only@0.01": "alone", "rule_based@0.01": "Hybrid: rule-based (ours)",
  "escalation@0.01": "Hybrid: confidence escalation", "override@0.01": "Hybrid: anomaly override", "weighted@0.01": "Hybrid: weighted score",
};

function HybridChart({ h }: { h: import("../api").HybridSummary }) {
  const label = (v: string) => v === "supervised_only@0.01" ? `${short(h.supervised)} alone` : v === "anomaly_only@0.01" ? `${short(h.anomaly)} alone` : VARIANT[v] ?? v;
  const sup = h.rows.find((x) => x.variant === "supervised_only@0.01"), ours = h.rows.find((x) => x.variant === h.headline);
  const better = sup?.unseen != null && ours?.unseen != null && ours.unseen > sup.unseen;
  return (
    <div>
      <HBars label="Never-seen attacks caught at 1% false alarms" data={h.rows.map((x) => ({ name: label(x.variant), value: x.unseen, highlight: x.variant === h.headline }))} />
      {sup && ours && <p className="mt-4 text-sm text-muted">
        {better ? <>Here the hybrid catches more never-seen attacks than {short(h.supervised)} alone ({pct1(ours.unseen)} against {pct1(sup.unseen)}), with {pct1(ours.unseen_fpr)} false alarms against {pct1(sup.unseen_fpr)}.</>
                : <>Here the hybrid does not beat {short(h.supervised)} alone ({pct1(ours.unseen)} against {pct1(sup.unseen)}): the normal-traffic detector separates new attacks too weakly to add much.</>}
        {h.latency && <> Scoring both models and fusing takes about {h.latency.us_per_row < 10 ? h.latency.us_per_row.toFixed(1) : Math.ceil(h.latency.us_per_row)} µs per flow in batch.</>}
      </p>}
    </div>
  );
}
