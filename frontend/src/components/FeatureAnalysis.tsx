import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api2, type Analysis } from "../api";

function Heatmap({ features, matrix }: { features: string[]; matrix: number[][] }) {
  const cell = 22;
  return (
    <div className="overflow-auto">
      <div className="inline-block">
        <div className="flex" style={{ marginLeft: 150 }}>
          {features.map((f) => <div key={f} style={{ width: cell, height: 110 }} className="text-[10px] text-muted overflow-hidden" title={f}><span style={{ writingMode: "vertical-rl" }}>{f.slice(0, 18)}</span></div>)}
        </div>
        {matrix.map((row, i) => (
          <div key={features[i]} className="flex items-center">
            <div style={{ width: 150 }} className="text-[10px] text-muted truncate pr-2 text-right" title={features[i]}>{features[i]}</div>
            {row.map((r, j) => (
              <div key={j} title={`${features[i]} × ${features[j]}: r = ${r.toFixed(3)}`} style={{ width: cell, height: cell, background: r >= 0 ? `rgba(10,124,134,${Math.abs(r)})` : `rgba(199,122,0,${Math.abs(r)})` }} />
            ))}
          </div>
        ))}
      </div>
      <p className="text-xs text-muted mt-1">Teal = positive correlation, amber = negative. Showing the highest-variance features.</p>
    </div>
  );
}

export default function FeatureAnalysis({ id }: { id: number }) {
  const [rows, setRows] = useState(20000);
  const [a, setA] = useState<Analysis | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const run = () => { setBusy(true); setErr(null); api2.analysis(id, rows).then(setA).catch((e) => setErr(e.message)).finally(() => setBusy(false)); };
  return (
    <div className="space-y-6">
      <p className="text-sm border-l-4 border-alert pl-3 max-w-2xl">Exploratory only. These statistics describe a sample of the whole dataset to help you understand it. They are <b>never</b> used to choose features for an experiment; that selection is fitted on the training split inside the preprocessing pipeline.</p>
      <div className="flex items-end gap-4">
        <label className="text-sm">Sample rows
          <select value={rows} onChange={(e) => setRows(+e.target.value)} className="ml-2 border border-rule bg-paper px-2 py-1">{[5000, 20000, 50000, 100000].map((n) => <option key={n} value={n}>{n.toLocaleString()}</option>)}</select>
        </label>
        <button onClick={run} disabled={busy} className="bg-signal text-white px-4 py-1.5 text-sm font-medium disabled:opacity-60">{busy ? "Analysing…" : a ? "Re-run analysis" : "Run analysis"}</button>
      </div>
      {err && <p role="alert" className="text-danger text-sm">{err}</p>}
      {a?.note && <p className="text-sm text-muted">{a.note}</p>}
      {a?.mutual_information && (<>
        <p className="text-xs text-muted">{a.sample_note} Analysed {a.n_rows.toLocaleString()} rows × {a.n_features} non-constant numeric features.</p>
        <section>
          <h3 className="font-display text-lg font-bold">Mutual information with Benign/Malicious</h3>
          <div style={{ height: a.mutual_information.length * 24 + 40 }}>
            <ResponsiveContainer><BarChart data={a.mutual_information} layout="vertical" margin={{ left: 20, right: 20 }}>
              <CartesianGrid horizontal={false} stroke="#c5ced5" /><XAxis type="number" tick={{ fontSize: 12 }} /><YAxis type="category" dataKey="feature" width={170} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v: number) => v.toFixed(4)} /><Bar dataKey="mi" fill="#0a7c86" />
            </BarChart></ResponsiveContainer>
          </div>
        </section>
        <section>
          <h3 className="font-display text-lg font-bold">Correlation structure</h3>
          {a.correlation_heatmap && <Heatmap {...a.correlation_heatmap} />}
          <h4 className="font-medium mt-4 text-sm">Pairs with |r| ≥ {a.correlation_threshold} ({a.high_correlation_pairs?.length ?? 0} shown, max 50)</h4>
          {a.high_correlation_pairs?.length ? (
            <div className="max-h-64 overflow-auto border border-rule mt-1"><table className="w-full text-sm"><tbody>{a.high_correlation_pairs.map((p) => (
              <tr key={p.a + p.b} className="border-b border-rule"><td className="p-1.5">{p.a}</td><td>{p.b}</td><td className="num text-right pr-2">{p.r.toFixed(3)}</td></tr>))}</tbody></table></div>
          ) : <p className="text-sm text-muted">None.</p>}
        </section>
        <section>
          <h3 className="font-display text-lg font-bold">PCA: variance explained per component</h3>
          <div style={{ height: 180 }}><ResponsiveContainer><BarChart data={(a.pca_explained_variance ?? []).map((v, i) => ({ pc: `PC${i + 1}`, v }))}>
            <CartesianGrid vertical={false} stroke="#c5ced5" /><XAxis dataKey="pc" tick={{ fontSize: 12 }} /><YAxis tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} tick={{ fontSize: 12 }} />
            <Tooltip formatter={(v: number) => `${(v * 100).toFixed(1)}%`} /><Bar dataKey="v" fill="#0a7c86" /></BarChart></ResponsiveContainer></div>
        </section>
      </>)}
    </div>
  );
}
