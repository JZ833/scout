import { stripCitations } from "./citations";
import type { Status, Verdict } from "./types";

const LABELS: Record<Status, string> = {
  supported: "Supported",
  unsupported: "Not supported",
  uncited: "No source",
  bad_citation: "Wrong source number",
  unchecked: "Couldn't check",
};

interface Props {
  verdicts: Verdict[];
  waiting: number; // claims still to be checked
  onCite: (n: number) => void;
}

export function Claims({ verdicts, waiting, onCite }: Props) {
  const good = verdicts.filter((v) => v.status === "supported").length;
  return (
    <section className="claims" aria-labelledby="claims-title">
      <h2 id="claims-title">Fact check</h2>
      <p className="note">
        {verdicts.length === 0 && waiting === 0
          ? "The report makes no claims, so there was nothing to check."
          : `${good} of ${verdicts.length + waiting} claims supported by the source they cite${waiting ? " so far" : ""}.`}
      </p>
      <ul>
        {verdicts.map((v, i) => (
          <li key={i} data-status={v.status}>
            <strong>{LABELS[v.status]}</strong>
            <div>
              <p>
                {stripCitations(v.claim)}{" "}
                {v.citations.map((n) => (
                  <button key={n} type="button" className="cite" onClick={() => onCite(n)} aria-label={`Show source ${n}`}>
                    {n}
                  </button>
                ))}
              </p>
              {v.reason && <p className="reason">{v.reason}</p>}
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}
