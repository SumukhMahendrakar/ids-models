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
  id: string; name: string; type: string; status: string; model: string | null;
  metrics: Record<string, number>; updated_at: string;
}
export interface Summary {
  datasets_loaded: number; models_trained: number; experiments_completed: number; experiments_total: number;
  best_model: { name: string; f1: number } | null; best_fpr: number | null;
  unseen_detection_rate: number | null; recent: ExperimentRow[];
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
