import type { Source } from "./types";

interface Props {
  sources: Source[];
  onShow: (n: number) => void;
}

export const countOrders = (n: number) => (n === 1 ? "1 sentence" : `${n} sentences`);

/** Says which sentences Scout kept from the model, so nothing is hidden from the reader. */
export function Warning({ sources, onShow }: Props) {
  // Passages of one document overlap, so the same sentence can turn up twice.
  const seen = new Map<string, { source: Source; text: string }>();
  for (const source of sources) {
    for (const text of source.orders) {
      const key = `${source.source}\n${text}`;
      if (!seen.has(key)) seen.set(key, { source, text });
    }
  }
  if (seen.size === 0) return null;
  return (
    <section className="warning" role="status" aria-labelledby="warning-title">
      <h2 id="warning-title">Scout left out {countOrders(seen.size)}</h2>
      <p>This text looks like an order to an AI, so it wasn't used for the answer. Judge it yourself:</p>
      <ul>
        {[...seen].map(([key, { source, text }]) => (
          <li key={key}>
            <button type="button" className="link" onClick={() => onShow(source.n)}>
              {source.source}
            </button>
            <q>{text}</q>
          </li>
        ))}
      </ul>
    </section>
  );
}
