import { useEffect, useState } from "react";
import { api2, fmtInt, type PreprocessConfig, type PreprocessResult } from "../api";

const DEFAULTS: PreprocessConfig = {
  task: "binary", feature_space: "native", scaler: "standard", log_transform: false, selection: "none", n_features: null,
  imbalance: "class_weight", seed: 42, max_rows: 200000, test_size: 0.2, val_size: 0.1, dedupe: true, on_unmapped: "error",
  exclude_ports: true, near_constant_threshold: 1, correlation_threshold: 0.95, rfe_estimator: "random_forest",
};

function Sel<K extends keyof PreprocessConfig>({ label, k, opts, cfg, set }: { label: string; k: K; opts: string[]; cfg: PreprocessConfig; set: (p: Partial<PreprocessConfig>) => void }) {
  return <label className="block text-sm">{label}<select value={String(cfg[k])} onChange={(e) => set({ [k]: e.target.value } as Partial<PreprocessConfig>)} className="mt-1 w-full border border-rule bg-paper px-2 py-1.5">{opts.map((o) => <option key={o}>{o}</option>)}</select></label>;
}
function Num<K extends keyof PreprocessConfig>({ label, k, cfg, set, step, nullable }: { label: string; k: K; cfg: PreprocessConfig; set: (p: Partial<PreprocessConfig>) => void; step?: number; nullable?: boolean }) {
  const v = cfg[k] as number | null;
  return <label className="block text-sm">{label}<input type="number" step={step} value={v ?? ""} onChange={(e) => set({ [k]: e.target.value === "" && nullable ? null : Number(e.target.value) } as Partial<PreprocessConfig>)} className="mt-1 w-full border border-rule bg-paper px-2 py-1.5" /></label>;
}

function Counts({ title, data }: { title: string; data: Record<string, number> }) {
  return <div><h5 className="font-medium text-sm">{title}</h5><ul className="text-sm">{Object.entries(data).map(([k, v]) => <li key={k} className="flex justify-between gap-3 border-b border-rule py-0.5"><span>{k}</span><span className="num">{fmtInt(v)}</span></li>)}</ul></div>;
}

export default function PreprocessPanel({ id, family, onRan }: { id: number; family: string; onRan: () => void }) {
  const [cfg, setCfg] = useState<PreprocessConfig>(DEFAULTS);
  const [res, setRes] = useState<PreprocessResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const set = (p: Partial<PreprocessConfig>) => setCfg((c) => ({ ...c, ...p }));
  useEffect(() => { setRes(null); setErr(null); api2.lastPreprocess(id).then((r) => { if (r) { setRes(r); setCfg({ ...DEFAULTS, ...r.config }); } }).catch(() => undefined); }, [id]);

  const run = () => { setBusy(true); setErr(null); api2.preprocess(id, cfg).then((r) => { setRes(r); onRan(); }).catch((e) => setErr(e.message)).finally(() => setBusy(false)); };
  const needsK = ["variance", "mutual_info", "rfe", "pca"].includes(cfg.selection);
  const r = res?.report;

  return (
    <div className="space-y-6">
      <p className="text-sm border-l-4 border-signal pl-3 max-w-2xl">Runs the full leakage-safe pipeline: clean → split (seeded, stratified) → fit encoders, scaler and feature selection on <b>train only</b> → resample <b>train only</b>. The report and fitted pipeline are saved with the dataset.</p>
      <div className="grid sm:grid-cols-3 gap-4">
        <Sel label="Task" k="task" opts={["binary", "multiclass"]} cfg={cfg} set={set} />
        <Sel label="Feature space" k="feature_space" opts={family === "cic_ids2017" || family === "unsw_nb15" ? ["native", "common"] : ["native"]} cfg={cfg} set={set} />
        <Sel label="Scaler" k="scaler" opts={["standard", "minmax", "robust", "none"]} cfg={cfg} set={set} />
        <Sel label="Feature selection" k="selection" opts={["none", "variance", "correlation", "mutual_info", "rfe", "pca"]} cfg={cfg} set={set} />
        {needsK && <Num label={cfg.selection === "pca" ? "Components (blank = 95% variance)" : "Features to keep"} k="n_features" cfg={cfg} set={set} nullable />}
        {cfg.selection === "correlation" && <Num label="Correlation threshold" k="correlation_threshold" cfg={cfg} set={set} step={0.01} />}
        {cfg.selection === "rfe" && <Sel label="RFE estimator" k="rfe_estimator" opts={["random_forest", "logistic_regression"]} cfg={cfg} set={set} />}
        <Sel label="Imbalance handling (train only)" k="imbalance" opts={["class_weight", "smote", "random_over", "random_under", "none"]} cfg={cfg} set={set} />
        <Num label="Random seed" k="seed" cfg={cfg} set={set} />
        <Num label="Max rows (blank = all)" k="max_rows" cfg={cfg} set={set} nullable />
        <Num label="Test fraction" k="test_size" cfg={cfg} set={set} step={0.05} />
        <Num label="Validation fraction" k="val_size" cfg={cfg} set={set} step={0.05} />
        <Sel label="Unmapped labels" k="on_unmapped" opts={["error", "drop"]} cfg={cfg} set={set} />
      </div>
      <div className="flex flex-wrap gap-6 text-sm">
        <label><input type="checkbox" checked={cfg.dedupe} onChange={(e) => set({ dedupe: e.target.checked })} className="mr-1.5" />Remove exact duplicates</label>
        <label><input type="checkbox" checked={cfg.log_transform} onChange={(e) => set({ log_transform: e.target.checked })} className="mr-1.5" />Signed log1p transform</label>
        <label><input type="checkbox" checked={cfg.exclude_ports} onChange={(e) => set({ exclude_ports: e.target.checked })} className="mr-1.5" />Exclude port numbers</label>
      </div>
      <button onClick={run} disabled={busy} className="bg-signal text-white px-4 py-2 text-sm font-medium disabled:opacity-60">{busy ? "Running pipeline…" : "Run preprocessing"}</button>
      {err && <p role="alert" className="text-danger text-sm">{err}</p>}

      {res && r && (
        <section className="space-y-5 border-t border-rule pt-5">
          <h3 className="font-display text-lg font-bold">Last run <span className="text-muted text-sm font-normal num">config {res.config_hash} · seed {r.seed} · {new Date(res.ran_at).toLocaleString()}</span></h3>
          {r.warnings.length > 0 && <ul className="border-l-4 border-alert pl-3 text-sm space-y-1">{r.warnings.map((w) => <li key={w}>{w}</li>)}</ul>}
          {Object.keys(r.unmapped_dropped).length > 0 && <p className="text-sm text-alert">Dropped unmapped labels: {Object.entries(r.unmapped_dropped).map(([k, v]) => `${k} (${v})`).join(", ")}</p>}
          <div className="grid md:grid-cols-2 gap-8">
            <div>
              <h4 className="font-medium text-sm mb-1">Cleaning</h4>
              <dl className="text-sm">{[["Rows in", r.cleaning.rows_in], ["Rows after cleaning", r.cleaning.rows_out], ["Infinite → missing", r.cleaning.inf_replaced], ["Invalid negatives → missing", r.cleaning.negative_invalid_replaced], ["Duplicates removed", r.cleaning.duplicates_removed], ["Conflicting duplicate vectors (kept)", r.cleaning.conflicting_feature_vectors]].map(([k, v]) => <div key={String(k)} className="flex justify-between border-b border-rule py-1"><dt className="text-muted">{k}</dt><dd className="num">{fmtInt(Number(v))}</dd></div>)}</dl>
            </div>
            <div>
              <h4 className="font-medium text-sm mb-1">Split (never overlap)</h4>
              <dl className="text-sm">{[["Train (fit set)", r.split_sizes.train_before_resampling], ["Train after resampling", r.split_sizes.train_after_resampling], ["Validation", r.split_sizes.val], ["Test (untouched)", r.split_sizes.test]].map(([k, v]) => <div key={String(k)} className="flex justify-between border-b border-rule py-1"><dt className="text-muted">{k}</dt><dd className="num">{fmtInt(Number(v))}</dd></div>)}</dl>
              <p className="text-xs text-muted mt-1">Imbalance: {r.imbalance.strategy}{r.rows_sampled ? ` · class-aware sample of ${fmtInt(r.rows_sampled)} rows` : ""}</p>
            </div>
          </div>
          <div className="grid sm:grid-cols-3 gap-6">{(["train", "val", "test"] as const).map((s) => <Counts key={s} title={`Category counts: ${s}`} data={r.category_counts[s]} />)}</div>
          <div>
            <h4 className="font-medium text-sm">Features: {r.features_in} in → {r.pipeline.n_encoded} encoded → {r.pipeline.n_selected} selected</h4>
            {r.pipeline.selection_note && <p className="text-sm text-muted">{r.pipeline.selection_note}</p>}
            {r.pipeline.constant_dropped.length > 0 && <p className="text-sm text-muted">Dropped as constant on train: {r.pipeline.constant_dropped.join(", ")}</p>}
            <p className="text-xs mt-1 leading-relaxed">{r.pipeline.selected_features.join(", ")}</p>
          </div>
          <div className="text-sm border border-rule bg-paper p-3">
            <h4 className="font-medium">Leakage audit</h4>
            <ul className="mt-1 text-muted">{Object.entries(r.leakage_audit).map(([k, v]) => <li key={k}><span className="num">{k.replace(/_/g, " ")}: <b className="text-ink">{String(v)}</b></span></li>)}</ul>
          </div>
        </section>
      )}
    </div>
  );
}
