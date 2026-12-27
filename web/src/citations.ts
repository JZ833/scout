// The same citation forms the backend reads: [1], [1, 2] and [1-3].
const CITATION = /\[(\d{1,3}(?:\s*[,–-]\s*\d{1,3})*)\]/g;
const PREFIX = "#source-";

/** Turn "[1, 3]" into Markdown links that the Report component draws as buttons. */
export function linkCitations(markdown: string): string {
  return markdown.replace(CITATION, (_, inside: string) =>
    numbers(inside).map((n) => `[${n}](${PREFIX}${n})`).join(""),
  );
}

/** Every source number a report cites. */
export function citedIn(markdown: string): Set<number> {
  return new Set([...markdown.matchAll(CITATION)].flatMap((match) => numbers(match[1] ?? "")));
}

/** "1, 3-5" -> [1, 3, 4, 5] */
function numbers(inside: string): number[] {
  return inside.split(",").flatMap((part) => {
    const [from = 0, to = from] = (part.match(/\d+/g) ?? []).map(Number);
    return Array.from({ length: Math.max(0, to - from + 1) }, (_, i) => from + i);
  });
}

/** The source number behind a link made by linkCitations, or null for any other link. */
export function citedNumber(href: string | undefined): number | null {
  const match = href?.match(/^#source-(\d+)$/);
  return match ? Number(match[1]) : null;
}

export function stripCitations(text: string): string {
  return text.replace(/\s*\[\d{1,3}(?:\s*[,–-]\s*\d{1,3})*\]/g, "").trim();
}
