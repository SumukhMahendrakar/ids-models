import { useEffect, useState } from "react";
import { FAMILY_LABEL, fmtInt, site, type DemoResult, type Prediction, type SiteStatus } from "../api";
import { Card, ErrorNote, Loading, PageHeader, Pill, Segmented } from "../components/ui";
import { short } from "../insights";

type Mode = "default" | "fpr1";
const FAMILIES = ["traditional", "deep", "anomaly"] as const;

function StepBox({ n, title, children }: { n: number; title: string; children: React.ReactNode }) {
  return (
    <div className="flex gap-3">
      <span className="h-7 w-7 shrink-0 rounded-full bg-signal-soft text-signal text-sm font-semibold grid place-items-center num" aria-hidden>{n}</span>
      <div className="flex-1 min-w-0">
        <h2 className="font-semibold"><span className="sr-only">Step {n}: </span>{title}</h2>
        <div className="mt-2 space-y-2">{children}</div>
      </div>
    </div>
  );
}

export default function Demo() {
  const [status, setStatus] = useState<SiteStatus | null>(null);
  const [statusErr, setStatusErr] = useState<string | null>(null);
  const [ds, setDs] = useState<number | null>(null);
  const [category, setCategory] = useState("");
  const [mode, setMode] = useState<Mode>("fpr1");
  const [row, setRow] = useState("");
  const [res, setRes] = useState<DemoResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  // poll while the server is still loading models
  useEffect(() => {
    let live = true, timer: number | undefined;
    const tick = () => site.status().then((s) => {
      if (!live) return;
      setStatus(s); setStatusErr(null);
      if (s.state === "starting") timer = window.setTimeout(tick, 1500);
    }).catch((e: Error) => { if (live) { setStatusErr(e.message); timer = window.setTimeout(tick, 4000); } });
    tick();
    return () => { live = false; clearTimeout(timer); };
  }, []);
  useEffect(() => { if (status?.datasets.length && ds === null) setDs(status.datasets[0].dataset_id); }, [status, ds]);

  const current = status?.datasets.find((d) => d.dataset_id === ds);
  const run = (index?: number) => {
    if (ds === null) return;
    setBusy(true); setErr(null);
    site.demo({ dataset_id: ds, index, category: index === undefined && category ? category : undefined })
      .then((r) => { setRes(r); setRow(String(r.index)); })
      .catch((e: Error) => setErr(e.message))
      .finally(() => setBusy(false));
  };
  const rowNum = Number(row);
  const rowValid = row.trim() !== "" && Number.isInteger(rowNum) && current && rowNum >= 0 && rowNum < current.test_rows;

  if (statusErr && !status) return <><PageHeader title="Live demo" /><div className="mt-6"><ErrorNote error={statusErr} /></div></>;
  if (!status || status.state === "starting") return <><PageHeader title="Live demo" /><Loading what={status?.message ?? "Connecting to the server"} /></>;
  if (status.state === "error") return <><PageHeader title="Live demo" /><div className="mt-6"><ErrorNote error={status.message} /></div></>;
  if (!status.datasets.length) return <><PageHeader title="Live demo" /><p className="mt-6 card p-5 text-muted">{status.message}</p></>;

  return (
    <div>
      <PageHeader eyebrow="Live demo" title="Watch every detector judge the same network flow"
        intro="Pick a real flow from the test data (traffic no model was trained on). Every trained detector scores it live, and you can see who raises the alarm." />

      <div className="mt-8 grid lg:grid-cols-[22rem_1fr] gap-6 items-start">
        <Card className="space-y-7 lg:sticky lg:top-24">
          <StepBox n={1} title="Choose the traffic">
            <label className="block text-sm">
              <span className="text-muted">Dataset</span>
              <select className="field mt-1 w-full" value={ds ?? ""} onChange={(e) => { setDs(+e.target.value); setCategory(""); setRes(null); setRow(""); }}>
                {status.datasets.map((d) => <option key={d.dataset_id} value={d.dataset_id}>{d.name}</option>)}
              </select>
            </label>
            <label className="block text-sm">
              <span className="text-muted">Kind of traffic</span>
              <select className="field mt-1 w-full" value={category} onChange={(e) => setCategory(e.target.value)}>
                <option value="">Any (as it appears in the data)</option>
                {current && Object.entries(current.categories).map(([c, n]) => <option key={c} value={c}>{c === "Benign" ? "Normal traffic" : c} ({fmtInt(n)} flows)</option>)}
              </select>
            </label>
          </StepBox>

          <StepBox n={2} title="Choose the alarm setting">
            <Segmented label="Alarm setting" value={mode} onChange={setMode}
              options={[{ value: "fpr1", label: "1% false-alarm budget" }, { value: "default", label: "Model default" }]} />
            <p className="text-sm text-muted">{mode === "fpr1"
              ? "Each detector's threshold is set so that only 1 in 100 normal flows would trigger an alarm (tuned on validation data)."
              : "Each detector uses its own built-in rule (for most: alarm when the attack probability is at least 50%)."}</p>
          </StepBox>

          <StepBox n={3} title="Run">
            <button className="btn btn-primary w-full justify-center" onClick={() => run()} disabled={busy}>
              {busy ? "Scoring…" : "Try a random example"}
            </button>
            <form className="flex gap-2 items-end" onSubmit={(e) => { e.preventDefault(); if (rowValid) run(rowNum); }}>
              <label className="text-sm flex-1">
                <span className="text-muted">or a specific flow (0–{current ? fmtInt(current.test_rows - 1) : "…"})</span>
                <input inputMode="numeric" className="field mt-1 w-full num" value={row} onChange={(e) => setRow(e.target.value.replace(/[^0-9]/g, ""))}
                  aria-invalid={row !== "" && !rowValid} />
              </label>
              <button className="btn btn-quiet" disabled={!rowValid || busy}>Score</button>
            </form>
            {row !== "" && !rowValid && <p className="text-xs text-danger">Enter a whole number between 0 and {current ? fmtInt(current.test_rows - 1) : "…"}.</p>}
          </StepBox>
        </Card>

        <section aria-live="polite" aria-busy={busy}>
          {err ? <ErrorNote error={err} retry={() => run()} />
            : !res ? (
              <div className="card p-10 text-center text-muted">
                <p className="text-lg">No flow scored yet.</p>
                <p className="mt-1 text-sm">Press <b>Try a random example</b> to start. {current ? `${current.models.length} detectors are loaded.` : ""}</p>
              </div>
            ) : <Output res={res} mode={mode} busy={busy} />}
        </section>
      </div>
    </div>
  );
}

/** A probability as a percentage, short enough to read: 0.1% to 99.9% with one decimal, the extremes compressed. */
function prob(x: number): string {
  const p = x * 100;
  if (p === 0 || p === 100 || (p >= 0.05 && p <= 99.95)) return `${p.toFixed(1)}%`;
  if (p > 99.95) return ">99.9%";
  return p < 0.0001 ? "<0.0001%" : `${Number(p.toPrecision(1))}%`;
}

function Output({ res, mode, busy }: { res: DemoResult; mode: Mode; busy: boolean }) {
  const [allFeatures, setAllFeatures] = useState(false);
  const verdicts = res.predictions.map((p) => p.verdict[mode]);
  const scored = verdicts.filter((v) => v !== null).length;
  const alarms = verdicts.filter((v) => v === true).length;
  const correct = res.predictions.filter((p) => p.verdict[mode] !== null && p.verdict[mode] === res.true_is_attack).length;
  const shown = allFeatures ? res.features : res.features.slice(0, 8);

  return (
    <div className={`space-y-5 ${busy ? "opacity-60" : ""}`}>
      <Card>
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="eyebrow">Flow #{fmtInt(res.index)} · {res.dataset_name} {res.sampled ? "test sample" : "test data"}</p>
            <p className="mt-2 text-lg">This flow is actually{" "}
              <Pill tone={res.true_is_attack ? "attack" : "benign"}>{res.true_is_attack ? `an attack: ${res.true_category}` : "normal traffic"}</Pill>
            </p>
          </div>
          <div className="text-right">
            <p className="text-3xl font-semibold num">{alarms}<span className="text-muted text-xl"> / {scored}</span></p>
            <p className="text-sm text-muted">detectors raise an alarm</p>
            <p className="text-sm mt-1"><b className="num">{correct}</b> of {scored} are right</p>
          </div>
        </div>
        {res.features.length > 0 && (
          <div className="mt-5 border-t border-rule pt-4">
            <p className="text-sm font-medium">What the detectors see <span className="text-muted font-normal">({res.features.length} measurements of this flow)</span></p>
            <dl className="mt-2 grid grid-cols-2 sm:grid-cols-4 gap-x-4 gap-y-2 text-sm">
              {shown.map((f) => (
                <div key={f.name} className="min-w-0"><dt className="text-muted truncate mono text-xs" title={f.name}>{f.name}</dt><dd className="num mono truncate">{f.value === null ? "–" : typeof f.value === "number" ? f.value.toLocaleString("en-US", { maximumSignificantDigits: 6 }) : f.value}</dd></div>
              ))}
            </dl>
            {res.features.length > 8 && <button className="mt-3 text-sm text-signal underline-offset-2 hover:underline" onClick={() => setAllFeatures(!allFeatures)}>{allFeatures ? "Show fewer" : `Show all ${res.features.length}`}</button>}
          </div>
        )}
      </Card>

      {FAMILIES.map((fam) => {
        const ps = res.predictions.filter((p) => p.family === fam);
        if (!ps.length) return null;
        return (
          <Card key={fam}>
            <h3 className="font-semibold">{FAMILY_LABEL[fam]}</h3>
            {fam === "anomaly" && <p className="text-sm text-muted mt-0.5">Trained on normal traffic only: they flag anything unusual.</p>}
            <ul className="mt-3 divide-y divide-rule">{ps.map((p) => <PredRow key={p.key} p={p} mode={mode} truth={res.true_is_attack} />)}</ul>
          </Card>
        );
      })}
      <p className="text-xs text-muted">Source: {res.source}. Scores are computed live by the saved models; times include only the model call.</p>
    </div>
  );
}

function PredRow({ p, mode, truth }: { p: Prediction; mode: Mode; truth: boolean }) {
  const v = p.verdict[mode], thr = p.thresholds[mode];
  const right = v !== null && v === truth;
  const proba = p.score_kind.startsWith("probability");
  return (
    <li className="py-3 grid grid-cols-[1fr_auto] sm:grid-cols-[minmax(0,12rem)_1fr_auto] gap-x-4 gap-y-1 items-center">
      <span className="font-medium" title={p.display}>{short(p.key, p.display)}</span>
      <span className="order-3 sm:order-none col-span-2 sm:col-span-1 text-sm text-muted">
        {proba ? <>attack probability <b className="num text-ink">{prob(p.score)}</b>{thr !== null && <> · alarm at ≥ <span className="num">{prob(thr)}</span></>}</>
          : <>{p.score_kind.startsWith("decision") ? "decision score" : "anomaly margin"} <b className="num text-ink">{p.score.toFixed(3)}</b>{thr !== null && <> · alarm at ≥ <span className="num">{thr.toFixed(3)}</span></>}</>}
        <span className="num"> · {p.ms < 1 ? "<1" : p.ms.toFixed(0)} ms</span>
      </span>
      <span className="flex items-center gap-2 justify-self-end">
        {v === null ? <span title={p.fpr1_note ?? "No 1% false-alarm threshold was found on validation data."}><Pill>no 1% setting</Pill></span>
          : <Pill tone={v ? "attack" : "benign"}>{v ? "Alarm" : "No alarm"}</Pill>}
        {v !== null && <span className={`text-sm w-14 ${right ? "text-ok" : "text-danger"}`}>{right ? "✓ right" : "✗ wrong"}</span>}
      </span>
    </li>
  );
}
