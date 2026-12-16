import { api, fmtInt, site, type DatasetSummary, type SiteResults } from "../api";
import { ErrorNote, Loading, PageHeader, Pill, Steps, useData } from "../components/ui";
import { byFamily, short } from "../insights";

function SplitBar({ s }: { s: { train_before_resampling: number; val: number; test: number } }) {
  const total = s.train_before_resampling + s.val + s.test;
  const parts = [["Train", s.train_before_resampling, "bg-signal"], ["Validate", s.val, "bg-signal/50"], ["Test", s.test, "bg-bar"]] as const;
  return (
    <figure aria-label={`Split: ${parts.map(([l, n]) => `${l} ${fmtInt(n)} flows`).join(", ")}`}>
      <div className="flex h-7 rounded-md overflow-hidden">
        {parts.map(([l, n, c]) => <div key={l} className={c} style={{ width: `${(100 * n) / total}%` }} />)}
      </div>
      <figcaption className="mt-2 grid grid-cols-3 text-xs text-muted">
        {parts.map(([l, n]) => <span key={l}><b className="text-ink">{l}</b><br /><span className="num">{fmtInt(n)}</span></span>)}
      </figcaption>
    </figure>
  );
}

function ThresholdSketch() {
  // an illustration of the idea (not data): normal scores on the left, attack scores on the right, a movable threshold
  return (
    <figure>
      <svg viewBox="0 0 240 90" className="w-full" role="img" aria-label="Illustration: normal and attack scores overlap; the alarm threshold is placed so only 1% of normal flows fall above it">
        <path d="M5 80 C 40 80, 50 15, 80 15 S 120 80, 160 80" fill="#a8b4bc" fillOpacity=".45" stroke="#6f7f88" />
        <path d="M80 80 C 120 80, 140 10, 175 10 S 220 80, 235 80" fill="#0b6f7a" fillOpacity=".25" stroke="#0b6f7a" />
        <line x1="138" y1="4" x2="138" y2="84" stroke="#16232b" strokeDasharray="3 3" />
        <text x="141" y="12" fontSize="9" fill="#16232b">alarm threshold</text>
        <text x="40" y="88" fontSize="9" fill="#5b6b74">normal</text>
        <text x="190" y="88" fontSize="9" fill="#0b6f7a">attack</text>
      </svg>
      <figcaption className="text-xs text-muted">Illustration only</figcaption>
    </figure>
  );
}

export default function HowItWorks() {
  const res = useData(site.results);
  const dss = useData(api.datasets);
  if (res.error || dss.error) return <ErrorNote error={(res.error ?? dss.error)!} retry={() => { res.retry(); dss.retry(); }} />;
  if (!res.data || !dss.data) return <Loading what="Loading" />;
  const r: SiteResults = res.data, datasets: DatasetSummary[] = dss.data;
  const first = r.datasets[0];
  const fam = first ? byFamily(first.models) : null;
  const loaco = r.datasets.find((d) => d.loaco)?.loaco;
  const families = Array.from(new Set(datasets.map((d) => d.family)));
  const named = (f: string) => datasets.filter((d) => d.family === f).reduce((a, d) => a + d.n_rows, 0);

  return (
    <div>
      <PageHeader eyebrow="How it works" title="From raw traffic to a fair comparison"
        intro="Every detector gets exactly the same data, the same split and the same evaluation, so any difference comes from the detector itself." />
      <div className="mt-8">
        <Steps items={[
          {
            title: "Collect labelled network traffic",
            body: <>Two public datasets record real network flows (one row per connection) and label each one as normal or as a type of attack. They were captured on different networks, which lets us test whether a detector travels.</>,
            visual: (
              <ul className="space-y-1.5 text-sm">
                {families.filter((f) => f !== "generic").map((f) => (
                  <li key={f} className="flex justify-between gap-3"><span className="font-medium">{f === "unsw_nb15" ? "UNSW-NB15" : f === "cic_ids2017" ? "CIC-IDS2017" : f}</span><span className="num text-muted">{fmtInt(named(f))} flows</span></li>
                ))}
              </ul>
            ),
          },
          {
            title: "Clean and split, without peeking",
            body: <>Broken values and exact duplicates are removed, then the rows are split into training, validation and test sets. Scaling and encoding are learned from the training rows only, so the test rows stay truly unseen.</>,
            visual: first?.split_sizes ? <SplitBar s={first.split_sizes} /> : undefined,
          },
          {
            title: "Train detectors from three families",
            body: <>Classic machine-learning models and deep neural networks learn from labelled examples. Anomaly detectors learn only what normal traffic looks like and flag anything unusual, so they can, in principle, catch new attacks. The autoencoder is a neural network that works the same way.</>,
            visual: fam && (
              <ul className="space-y-2 text-sm">
                {(["traditional", "deep", "anomaly"] as const).map((k) => (
                  <li key={k}><Pill tone={k === "anomaly" ? "accent" : "neutral"}>{fam[k].length} {k === "traditional" ? "classic ML" : k === "deep" ? "deep learning" : "anomaly"}</Pill>
                    <span className="block text-xs text-muted mt-1">{fam[k].map((m) => short(m.key, m.display)).join(", ")}</span></li>
                ))}
              </ul>
            ),
          },
          {
            title: "Set the alarm threshold on a false-alarm budget",
            body: <>A detector outputs a score, and a threshold turns it into “alarm” or “no alarm”. Instead of trusting each model's default, we also place the threshold so that only 1% (and 0.1%) of normal validation flows would raise an alarm, then count how many attacks are still caught on the test set.</>,
            visual: <ThresholdSketch />,
          },
          {
            title: "Test on attacks the detector has never seen",
            body: <>In <b>leave-one-attack-out</b> runs one attack type is removed from training completely and only appears in the test set. In <b>cross-dataset</b> runs a detector trained on one dataset is tested on the other, using only the measurements both datasets share.</>,
            visual: loaco && (
              <div>
                <p className="text-xs text-muted mb-1.5">Attack types withheld one at a time</p>
                <div className="flex flex-wrap gap-1.5">{loaco.columns.map((c, i) => <Pill key={c} tone={i === 0 ? "attack" : "neutral"}>{c}</Pill>)}</div>
              </div>
            ),
          },
        ]} />
      </div>
      <p className="mt-8 text-sm text-muted">Want the full detail? Every step can be inspected and re-run in the <a className="text-signal underline" href="#dashboard">research lab</a>.</p>
    </div>
  );
}
