import { site, pct1 } from "../api";
import { Card, ErrorNote, Loading, Stat, useData } from "../components/ui";
import { bestAt1pct, bestF1, bestUnseen, modelCount } from "../insights";

const familyNote = (keys: { key: string; family: string }[]) => {
  const c = (f: string) => new Set(keys.filter((k) => k.family === f).map((k) => k.key)).size;
  return `${c("traditional")} classic ML, ${c("deep")} deep learning, ${c("anomaly")} anomaly detectors, all on the same data split.`;
};

export default function Home() {
  const { data: r, error, retry } = useData(site.results);

  const f1 = r && bestF1(r), at1 = r && bestAt1pct(r), unseen = r && bestUnseen(r);
  const n = r ? modelCount(r) : 0;
  const names = r ? r.datasets.map((d) => d.name) : [];

  return (
    <div className="space-y-14">
      <section className="grid lg:grid-cols-[1.25fr_1fr] gap-10 items-center">
        <div>
          <p className="eyebrow">M.Tech minor project · network security</p>
          <h1 className="mt-2 text-4xl md:text-5xl font-semibold tracking-tight leading-[1.1]">IDS Research Platform</h1>
          <p className="mt-4 text-xl font-semibold text-signal leading-snug">Which intrusion detector raises the fewest false alarms, and which still catches attacks it has never seen?</p>
          <p className="mt-4 text-lg text-muted leading-relaxed max-w-xl">
            An intrusion detection system watches network traffic and raises an alarm when something looks like an attack.
            Most published detectors score well on paper, yet in practice they bury analysts in false alarms and miss new kinds of attack.
          </p>
          <div className="mt-7 flex flex-wrap gap-3">
            <a href="#demo" className="btn btn-primary">Try the live demo <span aria-hidden>→</span></a>
            <a href="#how" className="btn btn-quiet">How it works</a>
          </div>
        </div>
        <Card className="bg-paper">
          <p className="eyebrow">What this project does</p>
          <ol className="mt-3 space-y-3">
            {[
              ["Compares", `${n || "Several"} detectors side by side: classic machine learning, deep learning and anomaly detectors.`],
              ["Caps false alarms", "Scores every detector at a fixed false-alarm budget, not only at its default setting."],
              ["Hides attack types", "Trains without one kind of attack, then checks whether it is still caught."],
              ["Switches datasets", "Trains on one public dataset and tests on another."],
            ].map(([t, b], i) => (
              <li key={t} className="flex gap-3">
                <span className="h-6 w-6 shrink-0 rounded-full bg-signal-soft text-signal text-sm font-semibold grid place-items-center num" aria-hidden>{i + 1}</span>
                <p><b>{t}.</b> <span className="text-muted">{b}</span></p>
              </li>
            ))}
          </ol>
        </Card>
      </section>

      <section aria-labelledby="numbers">
        <h2 id="numbers" className="text-xl font-semibold">Key results so far</h2>
        <p className="mt-1 text-sm text-muted">Read live from the experiment results{names.length ? ` (${names.join(", ")})` : ""}.</p>
        {error ? <div className="mt-4"><ErrorNote error={error} retry={retry} /></div> : !r ? <Loading what="Loading results" /> : (
          <div className="mt-4 grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <Stat value={n} label="detectors compared" note={familyNote(r.datasets.flatMap((d) => d.models))} />
            <Stat value={f1 ? f1.value.toFixed(3) : "–"} label="best F1 score" note={f1 ? `${f1.model} on ${f1.dataset}. F1 balances missed attacks and false alarms (1.0 is perfect).` : "No finished run yet."} />
            <Stat accent value={at1 ? pct1(at1.value) : "–"} label="attacks caught at 1% false alarms" note={at1 ? `${at1.model} on ${at1.dataset}, when only 1 in 100 normal flows may trigger an alarm.` : "No finished run yet."} />
            <Stat accent value={unseen ? pct1(unseen.value) : "–"} label="never-seen attacks caught" note={unseen ? `${unseen.model} on ${unseen.dataset}, averaged over attack types hidden from training.` : "Leave-one-attack-out runs are still training."} />
          </div>
        )}
        {r && r.counts.experiments_active > 0 && (
          <p className="mt-3 text-sm text-muted">{r.counts.experiments_active} more experiment{r.counts.experiments_active === 1 ? " is" : "s are"} training; these numbers update as they finish.</p>
        )}
      </section>

      <section className="grid md:grid-cols-3 gap-4">
        {[
          ["#demo", "Live demo", "Pick a real network flow and watch every detector judge it."],
          ["#results", "Results", "The main comparison in a few simple charts."],
          ["#details", "Detailed results", "Every metric for every model, with filters."],
        ].map(([href, t, b]) => (
          <a key={href} href={href} className="card p-5 hover:border-signal group">
            <p className="font-semibold group-hover:text-signal">{t} <span aria-hidden>→</span></p>
            <p className="mt-1 text-sm text-muted">{b}</p>
          </a>
        ))}
      </section>
    </div>
  );
}
