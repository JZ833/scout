import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import { Sources } from "./Sources";

// What the passage looks like on the page. Passages arrive as one long line.
const shown = (text: string, name = "notes.md") => {
  const source = { n: 1, id: `${name}::0`, source: name, text, questions: [], orders: [], section: "" };
  const html = renderToStaticMarkup(<Sources sources={[source]} cited={new Set([1])} open={1} onOpen={() => {}} />);
  return /<p>([\s\S]*)<\/p>/.exec(html)?.[1];
};

test("bold, italic and code show without their marks", () => {
  expect(shown("**Researcher** *never* uses `app/llm.py`.")).toBe("Researcher never uses app/llm.py.");
});

test("a table shows one row per line", () => {
  expect(shown("Files: | File | Role | |---|:---:| | `a.py` | The agents | | `b.py` | Settings | Done."))
    .toBe("Files:\nFile · Role\na.py · The agents\nb.py · Settings · Done.");
});

test("a table cut off by the edge of a passage still reads well", () => {
  expect(shown("The agents | | `b.py` | Settings |")).toBe("The agents\nb.py · Settings");
});

test("links show their label", () => {
  expect(shown("See [the guide](https://a.example/x_(y)), [[Home]] and [[Home|my list]].")).toBe(
    "See the guide, Home and my list.",
  );
});

test("headings and list items start on a new line", () => {
  expect(shown("# Scout It works. ## Parts Four agents: - **Planner** plans. - Writer writes.")).toBe(
    "Scout It works.\nParts Four agents:\n- Planner plans.\n- Writer writes.",
  );
});

test("marks that carry meaning stay", () => {
  for (const text of [
    "2**3 and 4**5 and 2 * 3 * 4",
    "my_file_name and __init__",
    "Track # 5 costs $5 - $6, and a | b",
    "Scores [1] and [2, 3], 5 > 3",
  ]) {
    expect(shown(text)).toBe(text.replace(/>/g, "&gt;"));
  }
});

test("marks inside code stay", () => {
  expect(shown("Use `a | b`, `2 ** 3` and `[[x]]`.")).toBe("Use a | b, 2 ** 3 and [[x]].");
});

test("only Markdown files are cleaned", () => {
  expect(shown("**a** | | b", "notes.txt")).toBe("**a** | | b");
});

test("a passage can't add tags to the page", () => {
  expect(shown("`<img src=x>` **<b>hi</b>**")).toBe("&lt;img src=x&gt; &lt;b&gt;hi&lt;/b&gt;");
});

test("quoted transcript lines and callouts start on a new line", () => {
  expect(shown("> [!note]- Full transcript > [00:05] Hello. > [1:02:09] Bye.")).toBe(
    "Full transcript\n[00:05] Hello.\n[1:02:09] Bye.",
  );
});

test("a code block cut off by the edge of a passage doesn't spoil the rest", () => {
  expect(shown("end of code ``` **Planner** reads `a | b` now.")).toBe("end of code Planner reads a | b now.");
});
