import { useState, type ReactNode } from "react";
import { pct1, site, type Group, type ModelRow, type SiteResults } from "../api";
import { FAMILY_COLOR, HBars, PairBars, modelColor } from "../components/charts";
import { Empty, ErrorNote, Loading, Segmented, useData } from "../components/ui";
import { best, short } from "../insights";

type DS = SiteResults["datasets"][number];
interface Item { key: string; name: string; family: string; value: number | null; base?: number | null }

const FAMS = ["traditional", "deep", "anomaly"] as const;
const FAM_NAME: Record<string, string> = { traditional: "Traditional ML", deep: "Deep Learning", anomaly: "Anomaly detection" };

/** The metric chosen in the filter bar. */
const METRICS: { key: string; label: string; get: (m: ModelRow) => number | null; crossKey?: string }[] = [
  { key: "f1", label: "F1 score", get: (m) => m.f1, crossKey: "f1" },
  { key: "recall", label: "Recall", get: (m) => m.recall, crossKey: "recall" },
  { key: "precision", label: "Precision", get: (m) => m.precision, crossKey: "precision" },
  { key: "accuracy", label: "Accuracy", get: (m) => m.accuracy },
  { key: "roc_auc", label: "ROC-AUC", get: (m) => m.roc_auc, crossKey: "roc_auc" },
  { key: "tpr1", label: "Recall at 1% false alarms", get: (m) => m.tpr_at_1pct_fpr },
];

const byValue = (xs: Item[]) => [...xs].sort((a, b) => (b.value ?? -1) - (a.value ?? -1));

export default function Results() {
  const { data: r, error, retry } = useData(site.results);
  const [dsId, setDsId] = useState<number | null>(null);
  const [metricKey, setMetricKey] = useState("f1");
  if (error) return <ErrorNote error={error} retry={retry} />;
  if (!r) return <Loading what="Loading results" />;
  if (!r.datasets.length) return <Empty>No finished experiments yet.</Empty>;

  const d = r.datasets.find((x) => x.dataset_id === dsId) ?? r.datasets[0];
  const metric = METRICS.find((m) => m.key === metricKey) ?? METRICS[0];
  const familyOf = (k: string, fallback?: string) => d.models.find((m) => m.key === k)?.family ?? fallback ?? "traditional";

  const overall: Item[] = d.models.map((m) => ({ key: m.key, name: short(m.key, m.display), family: m.family, value: metric.get(m) }));

  const g = d.loaco;
  const unseen: Item[] = (g?.models ?? []).map((k) => ({ key: k, name: short(k), family: familyOf(k, g?.families?.[k]), value: g?.mean_unseen_detection_rate?.[k] ?? null }));

  return (
    <div className="space-y-8">
      {/* ---------- filters, always on top ---------- */}
      <div className="sticky top-16 z-30 -mx-4 md:-mx-6 px-4 md:px-6 py-3 bg-ground/95 backdrop-blur border-b border-rule">
        <div className="flex flex-wrap items-end gap-x-8 gap-y-3">
          <div>
            <p className="eyebrow mb-1">1. Dataset</p>
            <Segmented label="Dataset" value={String(d.dataset_id)} onChange={(v) => setDsId(+v)} options={r.datasets.map((x) => ({ value: String(x.dataset_id), label: x.name }))} />
          </div>
          <div>
            <label htmlFor="metric" className="eyebrow mb-1 block">2. Metric (for the first and the cross-dataset charts)</label>
            <select id="metric" className="field" value={metric.key} onChange={(e) => setMetricKey(e.target.value)}>
              {METRICS.map((m) => <option key={m.key} value={m.key}>{m.label}</option>)}
            </select>
          </div>
          <ColorKey />
        </div>
      </div>

      <h1 className="text-2xl md:text-3xl font-semibold tracking-tight">Results on {d.name}</h1>

      <Section n={1} title="Overall performance" showing={metric.label}>
        <FamilyExplorer items={overall} label={metric.label} />
      </Section>

      <Section n={2} title="Attacks the models have never seen" showing="Recall on unseen attack types (average over all hidden types)">
        <p className="mb-4 text-sm text-muted">Each attack type is removed from training in turn, then the model is tested on it.</p>
        {g ? <FamilyExplorer items={unseen} label="Recall on unseen attacks" /> : <Empty>Still training for this dataset.</Empty>}
      </Section>

      <Section n={3} title="Trained on one dataset, tested on the other" showing={r.cross && !metric.crossKey ? "F1 score (the selected metric is not measured here)" : metric.label}>
        {r.cross ? <CrossSection g={r.cross} metricKey={metric.crossKey ?? "f1"} metricLabel={metric.crossKey ? metric.label : "F1 score"} fam={(k, f) => familyOf(k, f)} /> : <Empty>Still training.</Empty>}
      </Section>

      <Section n={4} title="Hybrid model (ML + anomaly detector)" showing="Recall on unseen attacks at 1% false alarms">
        {d.hybrid ? <HybridChart h={d.hybrid} /> : <Empty>Not evaluated on this dataset yet.</Empty>}
      </Section>
    </div>
  );
}

function ColorKey() {
  return (
    <div className="flex flex-wrap items-center gap-3 text-sm text-muted pb-1.5">
      {FAMS.map((f) => (
        <span key={f} className="inline-flex items-center gap-1.5"><span className="h-3 w-3 rounded-sm" style={{ background: FAMILY_COLOR[f] }} />{FAM_NAME[f]}</span>
      ))}
    </div>
  );
}

function Section({ n, title, showing, children }: { n: number; title: string; showing: string; children: ReactNode }) {
  return (
    <section className="card p-5 md:p-6">
      <div className="flex flex-wrap items-start justify-between gap-2 mb-4">
        <h2 className="text-xl font-semibold"><span className="text-muted">{n}.</span> {title}</h2>
        <span className="text-sm rounded-full bg-signal-soft text-signal px-3 py-1">Showing: <b>{showing}</b></span>
      </div>
      {children}
    </section>
  );
}

/** Best model per category first; click a category to see every model in it. */
function FamilyExplorer({ items, label, chart }: { items: Item[]; label: string; chart?: (rows: Item[]) => ReactNode }) {
  const [sel, setSel] = useState<string | null>(null);
  const fams = FAMS.filter((f) => items.some((i) => i.family === f && i.value !== null));
  if (!fams.length) return <Empty>No finished runs yet.</Empty>;
  const rows = sel === "all" ? byValue(items) : sel ? byValue(items.filter((i) => i.family === sel)) : [];
  const top = rows.find((x) => x.value !== null);
  return (
    <div>
      <p className="text-sm text-muted mb-3">Best model in each category. Click a card to see every model in it.</p>
      <div className="grid sm:grid-cols-3 gap-3">
        {fams.map((f) => {
          const b = best(items.filter((i) => i.family === f), (i) => i.value)!;
          const on = sel === f, color = FAMILY_COLOR[f], n = items.filter((i) => i.family === f && i.value !== null).length;
          return (
            <button key={f} type="button" aria-pressed={on} onClick={() => setSel(on ? null : f)}
              className="card p-4 text-left hover:shadow-md transition-shadow" style={{ borderTop: `6px solid ${color}`, boxShadow: on ? `0 0 0 2px ${color}` : undefined }}>
              <p className="text-sm font-medium" style={{ color }}>Best {FAM_NAME[f]}</p>
              <p className="mt-1 text-3xl font-semibold num">{pct1(b.value)}</p>
              <p className="mt-1 font-medium">{b.name}</p>
              <div className="mt-3 h-2 rounded-full bg-faint overflow-hidden"><div className="h-full" style={{ width: `${(b.value ?? 0) * 100}%`, background: color }} /></div>
              <p className="mt-2 text-xs text-muted">{on ? "Showing all " : "Click to see all "}{n} model{n === 1 ? "" : "s"}</p>
            </button>
          );
        })}
      </div>
      {fams.length > 1 && <button type="button" onClick={() => setSel(sel === "all" ? null : "all")} className="mt-3 text-sm text-signal underline">{sel === "all" ? "Hide all models" : "Show all models together"}</button>}

      <div className="mt-5">
        {!sel ? (
          <p className="rounded-lg border border-dashed border-rule p-6 text-center text-muted text-sm">Select a category above to see the scores of all its models.</p>
        ) : (
          <div>
            <h3 className="font-semibold mb-2">{sel === "all" ? "All models" : FAM_NAME[sel]} · {label}</h3>
            {chart ? chart(rows) : (
              <HBars label={label} data={rows.map((x) => ({ name: x === top ? `★ ${x.name}` : x.name, value: x.value, color: modelColor(x.key) }))} />
            )}
            <p className="mt-2 text-xs text-muted">★ = best in this view.</p>
          </div>
        )}
      </div>
    </div>
  );
}

function CrossSection({ g, metricKey, metricLabel, fam }: { g: Group; metricKey: string; metricLabel: string; fam: (k: string, f?: string) => string }) {
  const [dir, setDir] = useState(g.columns[0]);
  const items: Item[] = g.models.map((k) => {
    const c = g.cells[k]?.[dir];
    return { key: k, name: short(k), family: fam(k, g.families?.[k]), value: c?.cross_dataset?.[metricKey] ?? null, base: c?.in_dataset?.[metricKey] ?? null };
  });
  return (
    <div>
      {g.columns.length > 1 && <div className="mb-4"><Segmented label="Direction" value={dir} onChange={setDir} options={g.columns.map((c) => ({ value: c, label: g.column_labels?.[c] ?? c }))} /></div>}
      <p className="mb-4 text-sm text-muted">A big gap between the two bars means the model does not carry over to a new network.</p>
      <FamilyExplorer items={items} label={`${metricLabel} on the other dataset`}
        chart={(rows) => <PairBars data={rows.map((x) => ({ name: x.name, a: x.base ?? null, b: x.value }))} a={`${metricLabel}: same dataset`} b={`${metricLabel}: other dataset`} />} />
    </div>
  );
}

const VARIANT: Record<string, string> = {
  "rule_based@0.01": "Hybrid: rule-based (ours)", "escalation@0.01": "Hybrid: confidence escalation",
  "override@0.01": "Hybrid: anomaly override", "weighted@0.01": "Hybrid: weighted score",
};

function HybridChart({ h }: { h: NonNullable<DS["hybrid"]> }) {
  const label = (v: string) => v === "supervised_only@0.01" ? `${short(h.supervised)} alone` : v === "anomaly_only@0.01" ? `${short(h.anomaly)} alone` : VARIANT[v] ?? v;
  const color = (v: string) => v === "supervised_only@0.01" ? FAMILY_COLOR.traditional : v === "anomaly_only@0.01" ? FAMILY_COLOR.anomaly : v === h.headline ? "#15803d" : "#86c79b";
  const sup = h.rows.find((x) => x.variant === "supervised_only@0.01"), ours = h.rows.find((x) => x.variant === h.headline);
  const better = sup?.unseen != null && ours?.unseen != null && ours.unseen > sup.unseen;
  return (
    <div>
      <HBars label="Unseen attacks caught at 1% false alarms" data={h.rows.map((x) => ({ name: label(x.variant), value: x.unseen, color: color(x.variant) }))} />
      {sup && ours && (
        <p className="mt-3 text-sm text-muted">
          {better ? <>The hybrid catches more unseen attacks than {short(h.supervised)} alone ({pct1(ours.unseen)} vs {pct1(sup.unseen)}).</>
            : <>The hybrid does not beat {short(h.supervised)} alone here ({pct1(ours.unseen)} vs {pct1(sup.unseen)}).</>}
        </p>
      )}
    </div>
  );
}
