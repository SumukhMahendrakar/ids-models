export default function Upcoming({ title, phase }: { title: string; phase: number }) {
  return (
    <div className="max-w-xl">
      <h1 className="font-display text-3xl font-bold">{title}</h1>
      <p className="mt-3 text-muted">This page is built in Phase {phase}. It is listed now so the navigation matches the project specification, but it shows no data until the underlying experiments exist.</p>
    </div>
  );
}
