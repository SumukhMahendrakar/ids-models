import { Component, useEffect, useState, type ReactNode } from "react";

/** Shared building blocks for the presentation pages: one look for cards, stat tiles, steps, states. */

export function PageHeader({ eyebrow, title, intro }: { eyebrow?: string; title: string; intro?: ReactNode }) {
  return (
    <header className="max-w-3xl">
      {eyebrow && <p className="eyebrow">{eyebrow}</p>}
      <h1 className="mt-1 text-3xl md:text-4xl font-semibold tracking-tight">{title}</h1>
      {intro && <p className="mt-3 text-lg text-muted leading-relaxed">{intro}</p>}
    </header>
  );
}

export function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <div className={`card p-5 md:p-6 ${className}`}>{children}</div>;
}

export function SectionTitle({ title, note }: { title: string; note?: ReactNode }) {
  return (
    <div className="mb-4">
      <h2 className="text-xl font-semibold">{title}</h2>
      {note && <p className="mt-1 text-sm text-muted max-w-3xl">{note}</p>}
    </div>
  );
}

export function Stat({ value, label, note, accent }: { value: ReactNode; label: string; note?: ReactNode; accent?: boolean }) {
  return (
    <div className="card p-5">
      <div className={`text-3xl md:text-4xl font-semibold num tracking-tight ${accent ? "text-signal" : ""}`}>{value}</div>
      <div className="mt-2 font-medium">{label}</div>
      {note && <p className="mt-1 text-sm text-muted leading-snug">{note}</p>}
    </div>
  );
}

export function Steps({ items }: { items: { title: string; body: ReactNode; visual?: ReactNode }[] }) {
  return (
    <ol className="space-y-4">
      {items.map((s, i) => (
        <li key={s.title} className="card p-5 md:p-6 grid md:grid-cols-[3rem_1fr_minmax(0,16rem)] gap-4 items-start">
          <span className="h-10 w-10 rounded-full bg-signal-soft text-signal font-semibold grid place-items-center num" aria-hidden>{i + 1}</span>
          <div>
            <h3 className="text-lg font-semibold"><span className="sr-only">Step {i + 1}: </span>{s.title}</h3>
            <div className="mt-1 text-muted leading-relaxed">{s.body}</div>
          </div>
          {s.visual && <div className="md:justify-self-end w-full">{s.visual}</div>}
        </li>
      ))}
    </ol>
  );
}

export function Loading({ what = "Loading" }: { what?: string }) {
  return (
    <div role="status" aria-live="polite" className="flex items-center gap-3 text-muted py-10">
      <span className="h-4 w-4 rounded-full border-2 border-rule border-t-signal animate-spin" aria-hidden />
      {what}…
    </div>
  );
}

export function ErrorNote({ error, retry }: { error: string; retry?: () => void }) {
  const offline = /Failed to fetch|NetworkError|502|503|504/i.test(error);
  return (
    <div role="alert" className="card p-5 border-danger/40 bg-danger-soft max-w-2xl">
      <p className="font-medium text-danger">{offline ? "The server is not reachable right now." : "Something went wrong."}</p>
      <p className="mt-1 text-sm">{offline ? "Start it with run.bat (Windows) or ./run.sh, then try again." : error}</p>
      {retry && <button onClick={retry} className="btn btn-quiet mt-3">Try again</button>}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="card p-5 text-muted">{children}</p>;
}

/** Fetch helper: data, error, loading and a retry, so every page handles the three states the same way. */
export function useData<T>(load: () => Promise<T>, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [n, setN] = useState(0);
  useEffect(() => {
    let live = true;
    setError(null);
    load().then((d) => live && setData(d)).catch((e: Error) => live && setError(e.message));
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, n]);
  return { data, error, retry: () => setN((x) => x + 1) };
}

export class ErrorBoundary extends Component<{ children: ReactNode; resetKey?: string }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) { return { error }; }
  componentDidUpdate(prev: { resetKey?: string }) {
    if (prev.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: null });
  }
  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div role="alert" className="card p-6 max-w-2xl">
        <p className="font-semibold">This page hit an unexpected error.</p>
        <p className="mt-1 text-sm text-muted">The rest of the site still works. Reloading usually fixes it.</p>
        <pre className="mt-3 text-xs bg-faint p-3 rounded overflow-auto mono">{this.state.error.message}</pre>
        <button className="btn btn-quiet mt-3" onClick={() => this.setState({ error: null })}>Try again</button>
      </div>
    );
  }
}

export function Pill({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "attack" | "benign" | "accent" }) {
  const cls = { neutral: "bg-faint text-muted", attack: "bg-danger-soft text-danger", benign: "bg-ok-soft text-ok", accent: "bg-signal-soft text-signal" }[tone];
  return <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ${cls}`}>{children}</span>;
}

export function Segmented<T extends string>({ value, onChange, options, label }: { value: T; onChange: (v: T) => void; options: { value: T; label: string }[]; label: string }) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-lg border border-rule bg-paper p-0.5">
      {options.map((o) => (
        <button key={o.value} role="radio" aria-checked={value === o.value} onClick={() => onChange(o.value)}
          className={`px-3 py-1.5 text-sm rounded-md ${value === o.value ? "bg-signal text-white" : "text-muted hover:text-ink"}`}>{o.label}</button>
      ))}
    </div>
  );
}
