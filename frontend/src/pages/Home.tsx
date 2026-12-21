import { pct1, site } from "../api";
import { Card, ErrorNote, Loading, useData } from "../components/ui";
import { best, short } from "../insights";
import { FAMILY_COLOR } from "../components/charts";

export default function Home() {
  const { data: r, error, retry } = useData(site.results);

  return (
    <div className="space-y-10">
      <section>
        <h1 className="text-3xl md:text-4xl font-semibold tracking-tight">Evaluating Traditional &amp; Deep Learning IDS Models</h1>
        <p className="mt-3 text-lg text-muted">Best models from each category, by F1 score.</p>
      </section>

      {error ? <ErrorNote error={error} retry={retry} /> : !r ? <Loading what="Loading results" /> : (
        <div className="space-y-6">
          {r.datasets.map((d) => {
            const ml = best(d.models.filter((m) => m.family === "traditional"), (m) => m.f1);
            const dl = best(d.models.filter((m) => m.family === "deep"), (m) => m.f1);
            return (
              <Card key={d.dataset_id}>
                <h2 className="text-lg font-semibold">{d.name}</h2>
                <div className="mt-3 grid sm:grid-cols-2 gap-4">
                  {[["Best Traditional ML", ml, FAMILY_COLOR.traditional], ["Best Deep Learning", dl, FAMILY_COLOR.deep]].map(([t, m, c]) => {
                    const row = m as typeof ml;
                    return (
                      <div key={t as string} className="rounded-lg bg-faint p-4" style={{ borderLeft: `6px solid ${c}` }}>
                        <p className="text-sm font-medium" style={{ color: c as string }}>{t as string}</p>
                        <p className="mt-1 text-3xl font-semibold num">{row ? pct1(row.f1) : "–"}</p>
                        <p className="mt-1 font-medium">{row ? short(row.key, row.display) : "No finished run yet"}</p>
                      </div>
                    );
                  })}
                </div>
              </Card>
            );
          })}
        </div>
      )}

      <div className="flex flex-wrap gap-3">
        <a href="#results" className="btn btn-primary">View results <span aria-hidden>→</span></a>
        <a href="#demo" className="btn btn-quiet">Live demo</a>
      </div>
    </div>
  );
}
