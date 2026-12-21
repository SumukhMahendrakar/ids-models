import { Bar, BarChart, CartesianGrid, Cell, LabelList, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

/** Chart colours. Each model family has its own colour; each model has its own colour too, the same on every chart. */
export const C = { accent: "#0b6f7a", muted: "#a8b4bc", mutedDark: "#6f7f88", grid: "#e6ebef", ink: "#16232b", danger: "#b3362b" };

export const FAMILY_COLOR: Record<string, string> = { traditional: "#2563eb", deep: "#ea580c", anomaly: "#7c3aed" };

const MODEL_COLOR: Record<string, string> = {
  random_forest: "#16a34a", xgboost: "#2563eb", lightgbm: "#0891b2", svm: "#9333ea", knn: "#ca8a04",
  decision_tree: "#65a30d", logistic_regression: "#64748b", mlp: "#ea580c", cnn1d: "#dc2626", lstm: "#db2777",
  gru: "#e11d48", cnn_lstm: "#c2410c", autoencoder: "#7c3aed", isolation_forest: "#0d9488", one_class_svm: "#4f46e5",
};
export const modelColor = (key: string) => MODEL_COLOR[key] ?? C.mutedDark;

const pctTick = (v: number) => `${Math.round(v * 100)}%`;

export interface BarDatum { name: string; value: number | null; highlight?: boolean; note?: string; color?: string }

/** Horizontal bar chart of one metric (0..1), sorted by the caller. A bar uses its own colour if given. Rows with no value are listed as "not available". */
export function HBars({ data, label, unit = "pct", height }: { data: BarDatum[]; label: string; unit?: "pct" | "num"; height?: number }) {
  const rows = data.filter((d) => d.value !== null) as (BarDatum & { value: number })[];
  const missing = data.filter((d) => d.value === null);
  const fmt = (v: number) => (unit === "pct" ? `${(v * 100).toFixed(1)}%` : v.toFixed(3));
  return (
    <figure>
      <div style={{ height: height ?? Math.max(120, rows.length * 34 + 30) }} aria-hidden>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} layout="vertical" margin={{ top: 0, right: 56, bottom: 0, left: 0 }} barCategoryGap={6}>
            <CartesianGrid horizontal={false} stroke={C.grid} />
            <XAxis type="number" domain={[0, 1]} tickFormatter={pctTick} tick={{ fontSize: 12, fill: C.mutedDark }} axisLine={false} tickLine={false} />
            <YAxis type="category" dataKey="name" width={190} tick={{ fontSize: 13, fill: C.ink }} axisLine={false} tickLine={false} />
            <Tooltip cursor={{ fill: "#f1f4f6" }} formatter={(v: number) => [fmt(v), label]} />
            <Bar dataKey="value" radius={[0, 4, 4, 0]} isAnimationActive={false}>
              {rows.map((d) => <Cell key={d.name} fill={d.color ?? (d.highlight ? C.accent : C.muted)} />)}
              <LabelList dataKey="value" position="right" formatter={fmt} style={{ fontSize: 12, fill: C.ink, fontVariantNumeric: "tabular-nums" }} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <figcaption className="sr-only">{label}: {rows.map((d) => `${d.name} ${fmt(d.value)}`).join("; ")}</figcaption>
      {missing.length > 0 && <p className="mt-2 text-xs text-muted">Not available for {missing.map((m) => m.name).join(", ")}{missing[0].note ? ` (${missing[0].note})` : ""}.</p>}
    </figure>
  );
}

/** Two values per row (e.g. same dataset vs other dataset). Colours can be passed in; defaults are green and orange. */
export function PairBars({ data, a, b, colorA = "#16a34a", colorB = "#ea580c" }: { data: { name: string; a: number | null; b: number | null }[]; a: string; b: string; colorA?: string; colorB?: string }) {
  return (
    <figure>
      <div style={{ height: Math.max(140, data.length * 52 + 50) }} aria-hidden>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} layout="vertical" margin={{ top: 0, right: 56, bottom: 0, left: 0 }} barCategoryGap={10}>
            <CartesianGrid horizontal={false} stroke={C.grid} />
            <XAxis type="number" domain={[0, 1]} tickFormatter={pctTick} tick={{ fontSize: 12, fill: C.mutedDark }} axisLine={false} tickLine={false} />
            <YAxis type="category" dataKey="name" width={190} tick={{ fontSize: 13, fill: C.ink }} axisLine={false} tickLine={false} />
            <Tooltip cursor={{ fill: "#f1f4f6" }} formatter={(v: number, n: string) => [`${(v * 100).toFixed(1)}%`, n]} />
            <Legend wrapperStyle={{ fontSize: 13 }} />
            <Bar dataKey="a" name={a} fill={colorA} radius={[0, 4, 4, 0]} isAnimationActive={false} />
            <Bar dataKey="b" name={b} fill={colorB} radius={[0, 4, 4, 0]} isAnimationActive={false}>
              <LabelList dataKey="b" position="right" formatter={(v: number) => `${(v * 100).toFixed(1)}%`} style={{ fontSize: 12, fill: C.ink }} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <figcaption className="sr-only">{data.map((d) => `${d.name}: ${a} ${d.a ?? "n/a"}, ${b} ${d.b ?? "n/a"}`).join("; ")}</figcaption>
    </figure>
  );
}
