import { Card, PageHeader, SectionTitle } from "../components/ui";

export default function About() {
  return (
    <div className="space-y-10">
      <PageHeader eyebrow="About" title="Why this project exists"
        intro="Intrusion detectors are usually ranked by accuracy on a single dataset. That hides the two things that decide whether one is usable: how many false alarms it raises, and whether it recognises attacks it was not trained on." />

      <div className="grid md:grid-cols-2 gap-6">
        <Card>
          <SectionTitle title="Motivation" />
          <div className="space-y-3 text-muted leading-relaxed">
            <p>A busy network produces millions of normal connections a day. A detector that is “99% accurate” can still raise thousands of false alarms, and analysts learn to ignore it.</p>
            <p>Attackers also change their methods. A detector that only memorised last year's attacks gives a false sense of safety.</p>
            <p>So this project asks two plain questions of every detector: how many attacks does it catch when false alarms are strictly limited, and how does it do on attack types it has never seen?</p>
          </div>
        </Card>
        <Card>
          <SectionTitle title="What is new here" />
          <ul className="space-y-3 text-muted leading-relaxed list-disc pl-5">
            <li><b className="text-ink">Fixed false-alarm budgets.</b> Every model is also judged at a 1% and 0.1% false-alarm rate, with thresholds chosen on validation data and checked on test data.</li>
            <li><b className="text-ink">Hidden attack types.</b> Leave-one-attack-out runs remove each attack type from training and measure how much of it is still caught.</li>
            <li><b className="text-ink">A second network.</b> Cross-dataset runs train on one public dataset and test on another, through a documented shared feature set.</li>
            <li><b className="text-ink">One fair pipeline.</b> Classic ML, deep learning and anomaly detectors all receive byte-identical data, and every result is saved as a readable file.</li>
          </ul>
        </Card>
      </div>

      <Card>
        <SectionTitle title="Team" />
        <p className="text-muted">M.Tech Minor Project (MCN433P), RV College of Engineering, Bengaluru.</p>
        <ul className="mt-3 grid sm:grid-cols-2 gap-3">
          {["Sumukh G Mahendrakar", "Yashas J Kumar"].map((n) => <li key={n} className="rounded-lg bg-faint px-4 py-3 font-medium">{n}</li>)}
        </ul>
      </Card>

      <Card>
        <SectionTitle title="Run it yourself" note="Needs Python 3.10 or newer and git. The first run sets everything up; after that it works offline." />
        <ol className="space-y-4 text-sm">
          <li><p className="font-medium">1. Get the code</p>
            <pre className="mt-1 bg-faint rounded-lg p-3 overflow-x-auto mono">git clone -b v2 https://github.com/SumukhMahendrakar/ids-models.git{"\n"}cd ids-models/ids-platform</pre></li>
          <li><p className="font-medium">2. Start it (one command)</p>
            <pre className="mt-1 bg-faint rounded-lg p-3 overflow-x-auto mono">run.bat        # Windows{"\n"}./run.sh       # macOS / Linux</pre>
            <p className="mt-1 text-muted">It creates a Python environment, installs the requirements, starts the server and opens this site at <span className="mono">http://127.0.0.1:8000</span>.</p></li>
          <li><p className="font-medium">3. Explore or retrain</p>
            <p className="mt-1 text-muted">The trained models and results ship with the code, so the demo and charts work straight away. To train again, put the dataset CSVs in <span className="mono">data/</span> and use the <a className="text-signal underline" href="#dashboard">research lab</a>.</p></li>
        </ol>
      </Card>

      <Card>
        <SectionTitle title="Datasets" />
        <ul className="space-y-2 text-muted">
          <li><b className="text-ink">UNSW-NB15</b>: Moustafa &amp; Slay, UNSW Canberra Cyber Range Lab, 2015.</li>
          <li><b className="text-ink">CIC-IDS2017</b>: Sharafaldin, Lashkari &amp; Ghorbani, Canadian Institute for Cybersecurity, University of New Brunswick, 2017.</li>
        </ul>
      </Card>
    </div>
  );
}
