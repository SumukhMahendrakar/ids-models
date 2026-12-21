import { useState } from "react";
import { fmtInt, research, type Explanation } from "../api";
import { short } from "../insights";
import { Card, Empty, ErrorNote, Loading, PageHeader, SectionTitle, Segmented, useData } from "../components/ui";

export default function Explainability() {
  const { data, error, retry } = useData(research.explanations);
  const [id, select] = useState("");
  if (error) return <ErrorNote error={error} retry={retry} />;
  if (!data) return <Loading />;
  const current = data.find(d => d.id === id) ?? data[0];
  return <div className="space-y-6">
    <PageHeader title="Explainability" intro="TreeSHAP attributes the model’s raw attack score to the features it used. These contributions describe model behaviour and cannot establish cause." />
    {current ? <>
      <label className="block text-sm">Baseline model
        <select className="field block max-w-full mt-1" value={current.id} onChange={e => select(e.target.value)}>
          {data.map(d => <option value={d.id} key={d.id}>{short(d.model)} · {d.dataset} · seed {d.seed}</option>)}
        </select>
      </label>
      <Attributions key={current.id} d={current} />
    </> : <Empty>No saved explanations for the current baseline models.</Empty>}
  </div>;
}

function Attributions({ d }: { d: Explanation }) {
  const [mode, setMode] = useState("global");
  const [category, pick] = useState(Object.keys(d.categories)[0]);
  const [all, expand] = useState(false);
  const group = mode === "global" ? d.global : d.categories[category];
  const sample = mode === "local" ? d.categories[category].example : null;
  const values = sample?.contributions ?? group.mean_absolute;
  const ranked = values.map((value, i) => ({ value, name: d.features[i] })).sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  const max = Math.abs(ranked[0].value) || 1;
  return <>
    <div className="flex flex-wrap gap-3 items-center">
      <Segmented value={mode} onChange={setMode} label="Explanation scope" options={[
        { value: "global", label: "All flows" }, { value: "class", label: "By category" }, { value: "local", label: "One flow" },
      ]} />
      {mode !== "global" && <select value={category} aria-label="True category" className="field max-w-full" onChange={e => pick(e.target.value)}>
        {Object.keys(d.categories).map(c => <option key={c}>{c}</option>)}
      </select>}
    </div>
    <Card>
      <SectionTitle title={sample ? "Contributions for test flow " + fmtInt(sample.test_index) : "Mean absolute contribution"}
        note={sample ? "The first sampled flow in this category. Positive contributions raise the attack score, negative contributions lower it. All features together explain the change from the base value." :
          "Averaged over " + fmtInt(group.n) + " sampled test flows. Larger values indicate a greater influence in either direction."} />
      {sample && <p className="num mb-4 text-sm">Base {sample.base.toFixed(3)} · Sum of contributions {values.reduce((a, b) => a + b, 0).toFixed(3)} · Raw score {sample.margin.toFixed(3)}</p>}
      <ol className="space-y-2">
        {ranked.slice(0, all ? ranked.length : 10).map(({ name, value }) =>
          <li key={name} className="grid grid-cols-[1fr_4.5rem] sm:grid-cols-[35%_1fr_4.5rem] gap-x-3 items-center text-sm">
            <span className="break-words">{name}</span>
            <div className="relative h-3 bg-faint max-sm:row-start-2" aria-hidden>
              <div className={"absolute h-full " + (value < 0 ? "bg-muted" : "bg-signal")}
                style={{ width: Math.abs(value) / max * (sample ? 50 : 100) + "%",
                  left: (sample ? 50 + Math.min(value, 0) / max * 50 : 0) + "%" }} />
              {sample && <span className="absolute left-1/2 h-full border-l border-ink" />}
            </div>
            <span className="num text-right">{value.toFixed(4)}</span>
          </li>)}
      </ol>
      {ranked.length > 10 && <button className="mt-5 text-sm text-signal underline" aria-expanded={all}
        onClick={() => expand(!all)}>{all ? "Show top ten" : "Show all " + ranked.length + " features"}</button>}
    </Card>
    <p className="text-sm text-muted">Scores use the model’s raw margin before conversion to a probability. The saved demo sample caps flows per category, so its mix differs from live traffic. Feature names refer to the encoded inputs.</p>
  </>;
}
