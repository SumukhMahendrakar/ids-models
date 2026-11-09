export interface DatasetSummary {
  id: number; name: string; version: number; source: string; description: string;
  original_filename: string; sha256: string; size_bytes: number; n_rows: number; n_cols: number;
  label_column: string | null; binary_column: string | null; status: string;
  duplicates: number; missing_total: number; inf_total: number; n_classes: number; created_at: string;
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
