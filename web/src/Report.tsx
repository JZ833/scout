import Markdown from "react-markdown";
import { citedNumber, linkCitations } from "./citations";

interface Props {
  report: string;
  known: Set<number>; // source numbers that exist
  onCite: (n: number) => void;
}

/**
 * Draws the report. The text comes from a model that has read untrusted
 * documents, so pictures and outside links are dropped: loading or clicking
 * one could send text from a private document to someone else's server.
 * react-markdown already ignores raw HTML.
 */
export function Report({ report, known, onCite }: Props) {
  return (
    <div className="prose">
      <Markdown
        disallowedElements={["img"]}
        components={{
          a({ href, children }) {
            const n = citedNumber(href);
            if (n === null) return <>{children}</>;
            if (!known.has(n)) return <span className="cite missing">{n}?</span>;
            return (
              <button type="button" className="cite" onClick={() => onCite(n)} aria-label={`Show source ${n}`}>
                {n}
              </button>
            );
          },
        }}
      >
        {linkCitations(report)}
      </Markdown>
    </div>
  );
}
