import { useEffect, useState } from "react";
import { api2, type Compat, type DatasetSummary } from "../api";

export default function Compatibility({ id, all }: { id: number; all: DatasetSummary[] }) {
  const others = all.filter((d) => d.id !== id && (d.family === "cic_ids2017" || d.family === "unsw_nb15"));
  const [other, setOther] = useState<number | null>(others[0]?.id ?? null);
  const [c, setC] = useState<Compat | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { setC(null); setErr(null); if (other !== null) api2.compat(id, other).then(setC).catch((e) => setErr(e.message)); }, [id, other]);

  if (others.length === 0) return <p className="text-sm text-muted max-w-xl">Upload a second dataset of a different family (CIC-IDS2017 and UNSW-NB15) to compare feature spaces. Cross-dataset experiments only use features with a documented counterpart.</p>;
  return (
    <div className="space-y-6">
      <label className="text-sm">Compare with
        <select value={other ?? ""} onChange={(e) => setOther(+e.target.value)} className="ml-2 border border-rule bg-paper px-2 py-1">{others.map((d) => <option key={d.id} value={d.id}>{d.name} v{d.version}</option>)}</select>
      </label>
      {err && <p role="alert" className="text-danger text-sm">{err}</p>}
      {c && (<>
        <p className="text-sm"><b>{c.common_features.length}</b> features can be built identically from both datasets. Use these (and only these) for cross-dataset runs.</p>
        {c.warnings.map((w) => <p key={w} role="alert" className="text-sm border-l-4 border-alert pl-3">{w}</p>)}
        <div className="overflow-x-auto"><table className="w-full text-sm">
          <thead><tr className="text-left text-muted border-b border-rule"><th className="py-1.5 font-medium">Common feature</th><th className="font-medium">Equivalence</th><th className="font-medium">{c.dataset_a} column</th><th className="font-medium">{c.dataset_b} column</th><th className="font-medium">In subset</th></tr></thead>
          <tbody>{c.table.map((r) => (
            <tr key={r.feature} className={`border-b border-rule ${r.in_common_subset ? "" : "text-muted"}`}>
              <td className="py-1.5"><div>{r.feature}</div><div className="text-xs text-muted">{r.description}</div></td>
              <td>{r.equivalence}</td><td>{r.source_a ?? "–"}</td><td>{r.source_b ?? "–"}</td><td>{r.in_common_subset ? "yes" : "no"}</td></tr>))}</tbody>
        </table></div>
        <section><h3 className="font-display text-lg font-bold">Deliberately excluded</h3>
          <ul className="divide-y divide-rule border-y border-rule text-sm mt-1">{c.excluded.map((e) => <li key={e.features} className="py-2"><div>{e.features}</div><div className="text-muted">{e.reason}</div></li>)}</ul></section>
      </>)}
    </div>
  );
}
