import type { ModelRow, SiteResults } from "./api";

/** Derived headline facts. Pure functions of /api/site/results: no number on the site is typed in by hand. */

export type DS = SiteResults["datasets"][number];

export const best = <T,>(xs: T[], f: (x: T) => number | null | undefined, lowest = false): T | null => {
  let out: T | null = null, bv = 0;
  for (const x of xs) {
    const v = f(x);
    if (v === null || v === undefined || Number.isNaN(v)) continue;
    if (out === null || (lowest ? v < bv : v > bv)) { out = x; bv = v; }
  }
  return out;
};

export interface Headline { value: number; model: string; dataset: string }

export function bestF1(r: SiteResults): Headline | null {
  const all = r.datasets.flatMap((d) => d.models.map((m) => ({ m, d })));
  const b = best(all, (x) => x.m.f1);
  return b && { value: b.m.f1!, model: b.m.display, dataset: b.d.name };
}

export function bestAt1pct(r: SiteResults): Headline | null {
  const all = r.datasets.flatMap((d) => d.models.map((m) => ({ m, d })));
  const b = best(all, (x) => x.m.tpr_at_1pct_fpr);
  return b && { value: b.m.tpr_at_1pct_fpr!, model: b.m.display, dataset: b.d.name };
}

/** Mean over withheld categories of the unseen-attack detection rate, best model (only when every fold finished). */
export function bestUnseen(r: SiteResults): Headline | null {
  let out: Headline | null = null;
  for (const d of r.datasets) {
    const g = d.loaco;
    if (!g?.mean_unseen_detection_rate) continue;
    for (const [k, v] of Object.entries(g.mean_unseen_detection_rate)) {
      if (v === null) continue;
      if (!out || v > out.value) out = { value: v, model: displayOf(d, k), dataset: d.name };
    }
  }
  return out;
}

export const displayOf = (d: DS, key: string) => d.models.find((m) => m.key === key)?.display ?? key;

export const modelCount = (r: SiteResults) => new Set(r.datasets.flatMap((d) => d.models.map((m) => m.key))).size;

export const byFamily = (rows: ModelRow[]) => ({
  traditional: rows.filter((m) => m.family === "traditional"),
  deep: rows.filter((m) => m.family === "deep"),
  anomaly: rows.filter((m) => m.family === "anomaly"),
});

/** Short display names for charts (the catalogue names are long). */
export const SHORT: Record<string, string> = {
  random_forest: "Random Forest", xgboost: "XGBoost", lightgbm: "LightGBM", svm: "SVM (RBF)", knn: "k-NN",
  decision_tree: "Decision Tree", logistic_regression: "Logistic Regression", mlp: "MLP", cnn1d: "1D-CNN", lstm: "LSTM",
  gru: "GRU", cnn_lstm: "CNN-LSTM", autoencoder: "Autoencoder", isolation_forest: "Isolation Forest", one_class_svm: "One-Class SVM",
};
export const short = (key: string, fallback?: string) => SHORT[key] ?? fallback ?? key;
