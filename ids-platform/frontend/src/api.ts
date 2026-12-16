export interface DatasetSummary {
  id: number; name: string; version: number; source: string; description: string;
  original_filename: string; sha256: string; size_bytes: number; n_rows: number; n_cols: number;
  label_column: string | null; binary_column: string | null; status: string;
  duplicates: number; missing_total: number; inf_total: number; n_classes: number; created_at: string;
  family: string; preprocessing: { config_hash: string; ran_at: string } | null;
}
export interface ColumnProfile {
  name: string; kind: "numeric" | "categorical"; missing: number; inf: number; negative: number;
  min: number | null; max: number | null; mean: number | null; n_unique: number | null; constant: boolean;
}
export interface DatasetProfile {
  class_distribution: Record<string, number>; constant_features: string[]; columns: ColumnProfile[];
  warnings: string[]; n_numeric: number; n_categorical: number;
}
export interface DatasetDetail extends DatasetSummary { profile: DatasetProfile }
export interface Preview { columns: string[]; rows: (string | number | null)[][] }
export interface ExperimentRow {
  id: string; name: string; type: string; status: string; family: string | null; model: string | null; dataset_id: number | null;
  seed: number | null; stage: string | null; progress: number; error: string | null; duration_s: number | null; parent_id: string | null;
  created_at: string; updated_at: string;
  headline: Partial<Record<"accuracy" | "precision" | "recall" | "f1" | "fpr" | "fnr" | "specificity" | "roc_auc" | "pr_auc", number | null>>;
  summary?: { epochs_run?: number | null; best_epoch?: number | null; n_parameters?: number | null; train_s: number | null; latency_ms_single: number | null; throughput: number | null; size_mb: number | null;
    tpr_at_1pct_fpr: number | null; "tpr_at_0.1pct_fpr": number | null; macro_f1: number | null; task: string | null };
}
export interface Summary {
  datasets_loaded: number; models_trained: number; experiments_completed: number; experiments_total: number;
  best_model: { name: string; f1: number } | null; best_fpr: number | null;
  unseen_detection_rate: number | null; recent: ExperimentRow[];
  experiments_running: number; best_fpr_model: string | null; best_fpr_min_recall: number;
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { const j = await r.json(); if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* non-JSON error */ }
    throw new Error(msg);
  }
  return r.status === 204 ? (undefined as T) : r.json();
}

export const api = {
  summary: () => req<Summary>("/api/experiments/summary"),
  datasets: () => req<DatasetSummary[]>("/api/datasets"),
  dataset: (id: number) => req<DatasetDetail>(`/api/datasets/${id}`),
  preview: (id: number, rows = 15) => req<Preview>(`/api/datasets/${id}/preview?rows=${rows}`),
  remove: (id: number) => req<void>(`/api/datasets/${id}`, { method: "DELETE" }),
  upload: (form: FormData) => req<DatasetSummary & { warnings: string[] }>("/api/datasets", { method: "POST", body: form }),
};

export const fmtInt = (n: number) => n.toLocaleString("en-US");
export const fmtBytes = (b: number) => b > 1e9 ? `${(b / 1e9).toFixed(2)} GB` : b > 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${(b / 1e3).toFixed(1)} KB`;
export const fmtNum = (n: number | null) => n === null ? "–" : Math.abs(n) >= 1e6 || (n !== 0 && Math.abs(n) < 1e-3) ? n.toExponential(2) : (+n.toFixed(3)).toString();

export interface MappingRow { raw: string; standard: string; count: number }
export interface Mapping {
  family: string; display: string; notes: string; label_column: string | null; binary_column: string | null;
  table: MappingRow[]; unmapped: Record<string, number>; known_families: string[];
  cross_dataset: { families: Record<string, { equivalence: string; rationale: string; [k: string]: unknown }>; cic_only: string[]; unsw_only: string[]; guidance: string };
}
export interface Analysis {
  n_rows: number; n_features: number; note?: string; scope_note?: string; sample_note?: string;
  variance_ranking?: { feature: string; variance: number }[];
  mutual_information?: { feature: string; mi: number }[];
  high_correlation_pairs?: { a: string; b: string; r: number }[]; correlation_threshold?: number;
  correlation_heatmap?: { features: string[]; matrix: number[][] };
  pca_explained_variance?: number[];
}
export interface PreprocessConfig {
  task: "binary" | "multiclass"; feature_space: "native" | "common"; scaler: string; log_transform: boolean;
  selection: string; n_features: number | null; imbalance: string; seed: number; max_rows: number | null;
  test_size: number; val_size: number; dedupe: boolean; on_unmapped: "error" | "drop"; exclude_ports: boolean;
  near_constant_threshold: number; correlation_threshold: number; rfe_estimator: string;
}
export interface PreprocessResult {
  config: PreprocessConfig; config_hash: string; ran_at: string; artifact: string;
  report: {
    seed: number; classes: string[]; features_in: number; rows_sampled: number | null; warnings: string[];
    cleaning: { rows_in: number; rows_out: number; inf_replaced: number; negative_invalid_replaced: number; duplicates_removed: number; conflicting_feature_vectors: number; negative_invalid_by_column: Record<string, number> };
    split_sizes: { train_before_resampling: number; train_after_resampling: number; val: number; test: number };
    category_counts: Record<"train" | "val" | "test", Record<string, number>>;
    pipeline: { fit_rows: number; constant_dropped: string[]; n_encoded: number; n_selected: number; selected_features: string[]; selection_note: string };
    imbalance: { strategy: string; rows_before: number; rows_after: number; warnings: string[] };
    leakage_audit: Record<string, string | number | boolean>;
    unmapped_dropped: Record<string, number>;
  };
}
export interface Compat {
  dataset_a: string; dataset_b: string; common_features: string[]; missing_a: string[]; missing_b: string[]; warnings: string[];
  table: { feature: string; description: string; equivalence: string; source_a: string | null; source_b: string | null; in_common_subset: boolean }[];
  excluded: { features: string; reason: string }[];
  label_mapping: Mapping["cross_dataset"];
}

const json = (body: unknown): RequestInit => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
export const api2 = {
  mapping: (id: number) => req<Mapping>(`/api/datasets/${id}/mapping`),
  setFamily: (id: number, family: string) => req<{ family: string }>(`/api/datasets/${id}/family`, { ...json({ family }), method: "PUT" }),
  analysis: (id: number, rows: number) => req<Analysis>(`/api/datasets/${id}/analysis?sample_rows=${rows}`),
  preprocess: (id: number, cfg: Partial<PreprocessConfig>) => req<PreprocessResult>(`/api/datasets/${id}/preprocess`, json(cfg)),
  lastPreprocess: (id: number) => req<PreprocessResult | null>(`/api/datasets/${id}/preprocess`),
  compat: (a: number, b: number) => req<Compat>(`/api/datasets/compatibility?a=${a}&b=${b}`),
};
export const pct = (n: number, d: number) => d ? `${((100 * n) / d).toFixed(2)}%` : "–";

export interface FixedFpr { target_fpr: number; threshold: number | null; val_fpr: number | null; val_tpr: number | null; reliable: boolean; reason: string | null; test_tpr: number | null; test_fpr: number | null }
export interface ExperimentDetail extends ExperimentRow {
  resumable?: boolean;
  config: { dataset_id: number; preprocessing: Partial<PreprocessConfig>; run: Record<string, unknown> };
  artifact_path: string | null;
  meta: { hardware?: { cpu_logical: number; ram_gb: number; platform: string }; prepared_from_cache?: boolean; dataset?: { name: string; version: number; n_rows: number } };
  metrics: {
    tp?: number; fp?: number; tn?: number; fn?: number; n?: number;
    fixed_fpr?: Record<string, FixedFpr>;
    per_category?: Record<string, { n: number; flagged_rate: number }>;
    multiclass?: { macro_f1: number; weighted_f1: number; accuracy: number; classes: string[]; confusion_matrix: number[][]; per_class: Record<string, { precision: number; recall: number; f1: number; support: number }> } | null;
    curves?: { roc?: { fpr: number[]; tpr: number[] }; pr?: { precision: number[]; recall: number[] } };
    timing?: { avg_epoch_s?: number; gpu_peak_mb?: number | null; tuning_s: number; train_s: number; predict_s_test: number; latency_ms_batch: number; latency_ms_single: number; throughput_samples_per_s: number; peak_rss_mb: number };
    model_info?: { algorithm: string; n_parameters?: number; device?: string; feature_order?: string; unsupervised?: boolean; threshold?: number | null; threshold_rule?: string | null; rows_per_epoch?: number | null; params: Record<string, unknown>; train_rows_used: number; train_rows_total: number; train_cap: number | null; size_mb: number; scale_notes: string; eval_rows: { val: number; test: number; val_total: number; test_total: number; eval_cap: number | null } };
    history?: { epoch: number; train_loss: number; val_loss: number; val_f1: number | null; lr: number; seconds: number; improved: boolean }[];
  convergence?: { epochs_run: number; best_epoch: number; best_val_loss: number; stopped_early: boolean; resumed_from_epoch: number | null; max_epochs: number };
  tuning?: { method: string; scoring: string; cv: number | null; n_candidates: number; tuning_rows: number; best_params: Record<string, unknown>; best_cv_score: number; wall_time_s: number; from_cache: boolean; notes: string[]; top: { params: Record<string, unknown>; mean_score: number; std_score: number }[] } | null;
  };
}
export interface EpochMetrics { epoch: number; train_loss: number; val_loss: number; val_f1: number | null; lr: number; seconds: number; improved: boolean }
export interface LogLine { ts: string; level: string; msg: string; epoch_metrics?: EpochMetrics }
export interface Algo { key: string; display: string; unsupervised?: boolean; defaults: Record<string, unknown>; random_space: Record<string, string>; weight_mode: string; probabilities: boolean; train_cap: number | null; tune_cap: number; eval_cap: number | null; notes: string; tags: string[] }
export interface Catalog { algorithms: Algo[]; deep: Algo[]; deep_available: boolean; deep_note: string | null; devices: string[]; data_budgets: { key: string; label: string; max_rows: number | null; note: string }[]; tuning: { methods: string[]; scoring_binary: string[]; scoring_multiclass: string[] } }
export interface Estimate { rows_used: number; rows_total: number; estimated_peak_ram_gb: number; available_ram_gb: number; total_ram_gb: number; fits: boolean; note: string }
export interface RunRequest {
  name?: string; dataset_id: number; models: string[]; preprocessing: Partial<PreprocessConfig>;
  tuning: { method: string; n_iter: number; cv: number; scoring: string; tuning_rows: number; trial_epochs: number };
  params: Record<string, Record<string, unknown>>; no_caps: boolean; fixed_fpr_targets: number[];
}
export const api3 = {
  catalog: () => req<Catalog>("/api/models/catalog"),
  estimate: (id: number, maxRows: number | null) => req<Estimate>(`/api/models/estimate?dataset_id=${id}${maxRows ? `&max_rows=${maxRows}` : ""}`),
  run: (r: RunRequest) => req<ExperimentRow[]>("/api/experiments", json(r)),
  list: () => req<ExperimentRow[]>("/api/experiments?limit=200"),
  get: (id: string) => req<ExperimentDetail>(`/api/experiments/${id}`),
  logs: (id: string, after: number) => req<{ lines: LogLine[]; next: number }>(`/api/experiments/${id}/logs?after=${after}`),
  cancel: (id: string) => req<unknown>(`/api/experiments/${id}/cancel`, { method: "POST" }),
  resume: (id: string) => req<unknown>(`/api/experiments/${id}/resume`, { method: "POST" }),
  reproduce: (id: string) => req<ExperimentRow>(`/api/experiments/${id}/reproduce`, { method: "POST" }),
  remove: (id: string) => req<void>(`/api/experiments/${id}`, { method: "DELETE" }),
};
export const ACTIVE = ["queued", "running"];
export const pctF = (x: number | null | undefined, d = 2) => (x === null || x === undefined ? "–" : `${(x * 100).toFixed(d)}%`);
export const secs = (x: number | null | undefined) => (x === null || x === undefined ? "–" : x < 90 ? `${x.toFixed(1)} s` : `${(x / 60).toFixed(1)} min`);
