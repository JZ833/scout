/**
 * Makes a passage from a Markdown file easy to read. Only the marks go: the
 * words stay, because the reader compares them with the report.
 *
 * react-markdown can't do this. Passages are stored as one long line, so it
 * would turn a passage that starts with "# Title" into one big heading, and it
 * can't see where a table row ends. Marks that could be part of the text, like
 * the stars in 2**3, stay.
 */
export function readable(text: string): string {
  // Code is set aside first: a | or ** inside it is not a mark.
  const code: string[] = [];
  const keep = (inside: string) => `\uE000${code.push(inside.trim()) - 1}\uE001`;

  let out = text
    .replace(/(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)/g, (_, _ticks, inside: string) => keep(inside))
    .replace(/`{3,}\s*/g, "") // half of a code block: the passage was cut inside it
    .replace(/!?\[\[(?:[^\][|]*\|)?([^\][|]+)\]\]/g, "$1") // [[Note|label]]
    .replace(/!?\[([^\][]+)\]\((?:[^()\s]|\([^()\s]*\))+\)/g, "$1") // [label](address)
    .replace(/(?<![\w*])\*\*(?=[^\s*])(.+?)(?<=[^\s*])\*\*(?![\w*])/g, "$1")
    .replace(/(?<![\w*])\*(?=[^\s*])([^*]+?)(?<=[^\s*])\*(?![\w*])/g, "$1")
    .replace(/(^|\s)>\s*\[![\w-]+\][+-]?\s*/g, "\n") // > [!note]-
    .replace(/(^|\s)>\s+(?=\[\d+:\d\d)/g, "\n") // > [12:34]
    .replace(/^#\s+|(^|\s)#{2,6}\s+/g, "\n") // one # can also be "Track # 5"
    .replace(/(?<=[.:!?])\s+- (?=\S)/g, "\n- ");

  const rule = /\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*/g; // |---|---|
  if (/\|\s+\|/.test(out) || out.search(rule) !== -1) {
    out = out
      .replace(rule, "\n")
      .replace(/\s*\|\s+\|\s*/g, "\n") // the end of one row and the start of the next
      .replace(/(^|\n|[.:!?]\s)\s*\|\s*/g, (_, before: string) => `${before.trim()}\n`)
      .replace(/\s*\|\s*$/, "")
      .replace(/\s+\|\s+/g, " · ");
  }

  return out
    .replace(/\uE000(\d+)\uE001/g, (_, i: string) => code[Number(i)] ?? "")
    .replace(/ *\n\s*/g, "\n")
    .trim();
}
