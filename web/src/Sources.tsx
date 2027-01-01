import { readable } from "./passage";
import { countOrders } from "./Warning";
import type { Source } from "./types";

interface Props {
  sources: Source[];
  cited: Set<number>;
  open: number | null;
  onOpen: (n: number | null) => void;
}

export function Sources({ sources, cited, open, onOpen }: Props) {
  const used = sources.filter((s) => cited.has(s.n));
  const unused = sources.filter((s) => !cited.has(s.n));
  const row = (s: Source) => (
    <li key={s.id} id={`source-${s.n}`} data-open={open === s.n}>
      <button type="button" aria-expanded={open === s.n} onClick={() => onOpen(open === s.n ? null : s.n)}>
        <b>{s.n}</b>
        <span>{s.source}</span>
      </button>
      {s.orders.length > 0 && <strong className="flag">{countOrders(s.orders.length)} left out</strong>}
      {s.section && <p className="section">Starts in section: {s.section}</p>}
      <p>{s.source.toLowerCase().endsWith(".md") ? readable(s.text) : s.text}</p>
    </li>
  );

  return (
    <section className="sources" aria-labelledby="sources-title">
      <h2 id="sources-title">Sources</h2>
      <ol>{used.map(row)}</ol>
      {unused.length > 0 && (
        // Stays open while one of its own passages is selected.
        <details open={used.length === 0 || unused.some((s) => s.n === open) || undefined}>
          <summary>
            {used.length ? `${unused.length} more found, not cited` : `${unused.length} found`}
          </summary>
          <ol>{unused.map(row)}</ol>
        </details>
      )}
    </section>
  );
}
