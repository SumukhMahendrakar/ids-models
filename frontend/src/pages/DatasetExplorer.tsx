import { useCallback, useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, fmtBytes, fmtInt, fmtNum, type DatasetDetail, type DatasetSummary, type Preview } from "../api";
import LabelMapping from "../components/LabelMapping";
import FeatureAnalysis from "../components/FeatureAnalysis";
import PreprocessPanel from "../components/PreprocessPanel";
import Compatibility from "../components/Compatibility";

const TABS = [["profile", "Profile"], ["labels", "Labels and mapping"], ["analysis", "Feature analysis"], ["preprocess", "Preprocessing"], ["compat", "Cross-dataset"]] as const;
type Tab = (typeof TABS)[number][0];

function Upload({ onDone }: { onDone: (d: DatasetSummary) => void }) {
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);

  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    setBusy(true); setMsg(null);
    try {
      const d = await api.upload(form);
      setMsg({ ok: true, text: `Registered ${d.name} v${d.version}: ${fmtInt(d.n_rows)} rows profiled.` });
      (e.target as HTMLFormElement).reset();
      onDone(d);
    } catch (err) { setMsg({ ok: false, text: (err as Error).message }); }
    finally { setBusy(false); }
  }
  const field = "w-full border border-rule bg-paper px-2.5 py-1.5 text-sm";
  return (
    <form onSubmit={submit} className="border border-rule bg-paper p-4 space-y-3">
      <h2 className="font-display text-lg font-bold">Upload dataset</h2>
      <label className="block text-sm">CSV file (.csv or .csv.gz)
        <input name="file" type="file" accept=".csv,.gz" required className={`${field} mt-1`} />
      </label>
      <div className="grid grid-cols-2 gap-3">
        <label className="block text-sm">Name<input name="name" placeholder="CIC-IDS2017" className={`${field} mt-1`} /></label>
        <label className="block text-sm">Source<input name="source" placeholder="UNB / UNSW URL" className={`${field} mt-1`} /></label>
      </div>
      <label className="block text-sm">Description<input name="description" className={`${field} mt-1`} /></label>
      <button disabled={busy} className="bg-signal text-white px-4 py-2 text-sm font-medium disabled:opacity-60">{busy ? "Uploading and profiling…" : "Upload and profile"}</button>
      {msg && <p role="status" className={`text-sm ${msg.ok ? "text-signal" : "text-danger"}`}>{msg.text}</p>}
    </form>
  );
}

function Detail({ id, all, onDeleted, onChanged }: { id: number; all: DatasetSummary[]; onDeleted: () => void; onChanged: () => void }) {
  const [tab, setTab] = useState<Tab>("profile");
  const [d, setD] = useState<DatasetDetail | null>(null);
  const [pv, setPv] = useState<Preview | null>(null);
  const [log, setLog] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { setTab("profile"); }, [id]);
  const reload = () => api.dataset(id).then(setD).catch((e) => setErr(e.message));
  useEffect(() => { setD(null); setPv(null); setErr(null); api.dataset(id).then(setD).catch((e) => setErr(e.message)); api.preview(id).then(setPv).catch(() => setPv(null)); }, [id]);
  if (err) return <p role="alert" className="text-danger">{err}</p>;
  if (!d) return <p className="text-muted">Loading…</p>;

  const p = d.profile;
  const classes = Object.entries(p.class_distribution).map(([name, count]) => ({ name, count }));
  const issues = p.columns.filter((c) => c.missing || c.inf || c.negative || c.constant);
  const meta: [string, string][] = [
    ["Rows", fmtInt(d.n_rows)], ["Columns", `${d.n_cols} (${p.n_numeric} numeric, ${p.n_categorical} categorical)`],
    ["File size", fmtBytes(d.size_bytes)], ["Label column", d.label_column ?? "not detected"],
    ["Binary column", d.binary_column ?? "none"], ["Duplicate rows", fmtInt(d.duplicates)],
    ["Missing values", fmtInt(d.missing_total)], ["Infinite values", fmtInt(d.inf_total)],
    ["SHA-256", d.sha256.slice(0, 16) + "…"], ["Source", d.source || "not recorded"],
  ];

  return (
    <div className="space-y-8">
      <header className="flex items-start justify-between gap-4">
        <div>
          <h2 className="font-display text-2xl font-bold">{d.name} <span className="text-muted text-lg">v{d.version}</span></h2>
          <p className="text-sm text-muted">{d.original_filename}{d.description && ` · ${d.description}`}</p>
        </div>
        <button onClick={() => confirm(`Delete ${d.name} v${d.version}? The stored file is removed too.`) && api.remove(d.id).then(onDeleted)} className="text-sm text-danger underline">Delete</button>
      </header>

      <p className="text-sm border-l-4 border-signal pl-3">Family: <b>{d.family}</b>. Preprocessing status: <b>{d.preprocessing ? `run on ${new Date(d.preprocessing.ran_at).toLocaleString()} (config ${d.preprocessing.config_hash})` : "not run yet"}</b>. Original labels are kept exactly as uploaded.</p>

      <div role="tablist" className="flex flex-wrap gap-x-6 border-b border-rule">
        {TABS.map(([k, label]) => <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)} className={`py-2 text-sm border-b-2 -mb-px ${tab === k ? "border-signal font-semibold" : "border-transparent text-muted"}`}>{label}</button>)}
      </div>
      {tab === "labels" && <LabelMapping id={id} onFamilyChanged={() => { reload(); onChanged(); }} />}
      {tab === "analysis" && <FeatureAnalysis id={id} />}
      {tab === "preprocess" && <PreprocessPanel id={id} family={d.family} onRan={() => { reload(); onChanged(); }} />}
      {tab === "compat" && <Compatibility id={id} all={all} />}
      {tab === "profile" && (<>
      {p.warnings.length > 0 && (
        <ul className="border-l-4 border-alert pl-3 space-y-1 text-sm">{p.warnings.map((w) => <li key={w}>{w}</li>)}</ul>
      )}

      <dl className="grid sm:grid-cols-2 gap-x-8 text-sm">{meta.map(([k, v]) => <div key={k} className="flex justify-between border-b border-rule py-1.5 gap-4"><dt className="text-muted">{k}</dt><dd className="num text-right">{v}</dd></div>)}</dl>

      <section>
        <div className="flex items-baseline justify-between">
          <h3 className="font-display text-lg font-bold">Class distribution ({classes.length})</h3>
          <label className="text-sm"><input type="checkbox" checked={log} onChange={(e) => setLog(e.target.checked)} className="mr-1.5" />Log scale (imbalance is extreme)</label>
        </div>
        {classes.length === 0 ? <p className="text-sm text-muted mt-2">No label column detected.</p> : (
          <div style={{ height: Math.max(160, classes.length * 28 + 40) }} className="mt-2">
            <ResponsiveContainer>
              <BarChart data={classes} layout="vertical" margin={{ left: 20, right: 20 }}>
                <CartesianGrid horizontal={false} stroke="#c5ced5" />
                <XAxis type="number" scale={log ? "log" : "linear"} domain={log ? [1, "auto"] : [0, "auto"]} allowDataOverflow tick={{ fontSize: 12 }} />
                <YAxis type="category" dataKey="name" width={130} tick={{ fontSize: 12 }} />
                <Tooltip formatter={(v: number) => fmtInt(v)} />
                <Bar dataKey="count" fill="#0a7c86" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </section>

      <section>
        <h3 className="font-display text-lg font-bold">Data-quality findings ({issues.length} of {p.columns.length} features)</h3>
        {issues.length === 0 ? <p className="text-sm text-muted mt-2">No missing, infinite, negative or constant features.</p> : (
          <div className="overflow-x-auto mt-2"><table className="w-full text-sm">
            <thead><tr className="text-left text-muted border-b border-rule"><th className="py-1.5 pr-3 font-medium">Feature</th><th className="font-medium text-right">Missing</th><th className="font-medium text-right">Infinite</th><th className="font-medium text-right">Negative</th><th className="font-medium pl-4">Constant</th></tr></thead>
            <tbody>{issues.map((c) => <tr key={c.name} className="border-b border-rule"><td className="py-1.5 pr-3">{c.name}</td><td className="num text-right">{fmtInt(c.missing)}</td><td className="num text-right">{fmtInt(c.inf)}</td><td className="num text-right">{fmtInt(c.negative)}</td><td className="pl-4">{c.constant ? "yes" : ""}</td></tr>)}</tbody>
          </table></div>
        )}
      </section>

      <section>
        <h3 className="font-display text-lg font-bold">Feature statistics</h3>
        <div className="overflow-auto max-h-96 mt-2 border border-rule"><table className="w-full text-sm">
          <thead className="sticky top-0 bg-paper"><tr className="text-left text-muted border-b border-rule"><th className="p-2 font-medium">Feature</th><th className="font-medium">Type</th><th className="font-medium text-right">Min</th><th className="font-medium text-right">Mean</th><th className="font-medium text-right pr-2">Max</th></tr></thead>
          <tbody>{p.columns.map((c) => <tr key={c.name} className="border-b border-rule"><td className="p-2">{c.name}</td><td className="text-muted">{c.kind}</td><td className="num text-right">{fmtNum(c.min)}</td><td className="num text-right">{fmtNum(c.mean)}</td><td className="num text-right pr-2">{fmtNum(c.max)}</td></tr>)}</tbody>
        </table></div>
        <p className="text-xs text-muted mt-1">Min, mean and max exclude missing and infinite values.</p>
      </section>

      {pv && (
        <section>
          <h3 className="font-display text-lg font-bold">Preview (first {pv.rows.length} rows)</h3>
          <div className="overflow-auto max-h-80 mt-2 border border-rule"><table className="text-xs whitespace-nowrap">
            <thead className="sticky top-0 bg-paper"><tr>{pv.columns.map((c) => <th key={c} className="p-1.5 text-left font-medium text-muted">{c}</th>)}</tr></thead>
            <tbody>{pv.rows.map((r, i) => <tr key={i} className="border-t border-rule">{r.map((v, j) => <td key={j} className="p-1.5 num">{v === null ? <span className="text-rule">null</span> : String(v)}</td>)}</tr>)}</tbody>
          </table></div>
        </section>
      )}
      </>)}
    </div>
  );
}

export default function DatasetExplorer() {
  const [list, setList] = useState<DatasetSummary[] | null>(null);
  const [sel, setSel] = useState<number | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const load = useCallback((select?: number) => api.datasets().then((l) => { setList(l); setSel(select ?? ((cur) => (cur && l.some((x) => x.id === cur) ? cur : l[0]?.id ?? null))); }).catch((e) => setErr(e.message)), []);
  useEffect(() => { load(); }, [load]);
  return (
    <div className="max-w-6xl">
      <h1 className="font-display text-3xl font-bold">Dataset Explorer</h1>
      {err && <p role="alert" className="text-danger mt-2">{err}</p>}
      <div className="mt-6 grid gap-8 lg:grid-cols-[22rem_1fr]">
        <div className="space-y-6">
          <Upload onDone={(d) => load(d.id)} />
          <div>
            <h2 className="font-display text-lg font-bold">Registered datasets</h2>
            {list === null ? <p className="text-sm text-muted mt-2">Loading…</p> : list.length === 0 ? <p className="text-sm text-muted mt-2">None yet.</p> : (
              <ul className="mt-2 border-y border-rule divide-y divide-rule">
                {list.map((d) => (
                  <li key={d.id}><button onClick={() => setSel(d.id)} aria-pressed={sel === d.id} className={`w-full text-left px-2 py-2 text-sm ${sel === d.id ? "bg-paper border-l-4 border-signal" : "border-l-4 border-transparent"}`}>
                    <div className="font-medium">{d.name} <span className="text-muted font-normal">v{d.version}</span></div>
                    <div className="text-xs text-muted num">{fmtInt(d.n_rows)} rows · {d.n_cols} cols · {fmtBytes(d.size_bytes)}</div>
                  </button></li>
                ))}
              </ul>
            )}
          </div>
        </div>
        <div className="min-w-0">{sel !== null ? <Detail id={sel} all={list ?? []} onDeleted={() => load()} onChanged={() => load(sel)} /> : <p className="text-muted">Upload a dataset to see its profile.</p>}</div>
      </div>
    </div>
  );
}
