import { useEffect, useState } from "react";
import { api2, fmtInt, pct, type Mapping } from "../api";

export default function LabelMapping({ id, onFamilyChanged }: { id: number; onFamilyChanged: () => void }) {
  const [m, setM] = useState<Mapping | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const load = () => api2.mapping(id).then(setM).catch((e) => setErr(e.message));
  useEffect(() => { setM(null); setErr(null); load(); }, [id]); // eslint-disable-line react-hooks/exhaustive-deps
  if (err) return <p role="alert" className="text-danger">{err}</p>;
  if (!m) return <p className="text-muted">Loading…</p>;
  const total = m.table.reduce((a, r) => a + r.count, 0);
  const unmapped = Object.keys(m.unmapped).length;
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end gap-6">
        <div>
          <div className="text-sm text-muted">Detected dataset family</div>
          <div className="font-display text-xl font-bold">{m.display}</div>
        </div>
        <label className="text-sm">Override family
          <select value={m.family} onChange={(e) => api2.setFamily(id, e.target.value).then(() => { load(); onFamilyChanged(); })} className="ml-2 border border-rule bg-paper px-2 py-1">
            {m.known_families.map((f) => <option key={f}>{f}</option>)}
          </select>
        </label>
      </div>
      {m.notes && <p className="text-sm border-l-4 border-signal pl-3">{m.notes}</p>}
      {unmapped > 0 && <p role="alert" className="text-sm border-l-4 border-danger pl-3">{unmapped} label value(s) have no explicit mapping and will stop preprocessing (or be dropped if you choose <i>drop</i>): {Object.entries(m.unmapped).map(([k, v]) => `${k} (${fmtInt(v)})`).join(", ")}.</p>}

      <section>
        <h3 className="font-display text-lg font-bold">Original label → standard category</h3>
        <p className="text-sm text-muted">Original labels are kept untouched in a separate column. Nothing is merged unless listed here.</p>
        <table className="w-full text-sm mt-2">
          <thead><tr className="text-left text-muted border-b border-rule"><th className="py-1.5 font-medium">Original ({m.label_column})</th><th className="font-medium">Standard category</th><th className="font-medium text-right">Rows</th><th className="font-medium text-right">Share</th></tr></thead>
          <tbody>{m.table.map((r) => (
            <tr key={r.raw} className="border-b border-rule"><td className="py-1.5">{r.raw}</td>
              <td className={r.standard === "UNMAPPED" ? "text-danger font-medium" : ""}>{r.standard}</td>
              <td className="num text-right">{fmtInt(r.count)}</td><td className="num text-right">{pct(r.count, total)}</td></tr>))}</tbody>
        </table>
      </section>

      <section>
        <h3 className="font-display text-lg font-bold">Cross-dataset families (CIC-IDS2017 ↔ UNSW-NB15)</h3>
        <p className="text-sm text-muted max-w-2xl">{m.cross_dataset.guidance}</p>
        <ul className="mt-2 divide-y divide-rule border-y border-rule text-sm">
          {Object.entries(m.cross_dataset.families).map(([name, f]) => (
            <li key={name} className="py-2"><b>{name}</b> <span className={f.equivalence === "exact" ? "text-signal" : "text-alert"}>({f.equivalence})</span>
              <div className="text-muted">{f.rationale}</div></li>))}
          <li className="py-2"><b>CIC-only</b> (no UNSW counterpart): {m.cross_dataset.cic_only.join(", ")}</li>
          <li className="py-2"><b>UNSW-only</b> (no CIC counterpart): {m.cross_dataset.unsw_only.join(", ")}</li>
        </ul>
      </section>
    </div>
  );
}
