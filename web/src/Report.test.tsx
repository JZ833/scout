import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import { citedIn, linkCitations, stripCitations } from "./citations";
import { Report } from "./Report";

const html = (report: string) =>
  renderToStaticMarkup(<Report report={report} known={new Set([1, 2, 3])} onCite={() => {}} />);

test("every citation form becomes links", () => {
  expect(linkCitations("A [1][3].")).toBe("A [1](#source-1)[3](#source-3).");
  expect(linkCitations("A [1, 3].")).toBe("A [1](#source-1)[3](#source-3).");
  expect(linkCitations("A [1-3].")).toBe("A [1](#source-1)[2](#source-2)[3](#source-3).");
  expect(linkCitations("A [note] and [2026].")).toBe("A [note] and [2026].");
});

test("cited sources are listed once", () => {
  expect([...citedIn("A [1][3]. B [1-2].")]).toEqual([1, 3, 2]);
});

test("claims are shown without their marks", () => {
  expect(stripCitations("Cats sleep [1][2].")).toBe("Cats sleep.");
});

test("citations are buttons, and made-up ones are flagged", () => {
  expect(html("Cats sleep [1].")).toContain('aria-label="Show source 1"');
  expect(html("Cats sleep [9].")).toContain("9?");
  expect(html("Cats sleep [9].")).not.toContain("<button");
});

test("nothing in a report can load or link to another website", () => {
  const out = html(
    '![x](https://evil.example/?q=secret) [click](https://evil.example) <img src="https://evil.example"> <https://evil.example/auto>',
  );
  // Raw HTML may show up as escaped text (&lt;img), but never as a real tag.
  expect(out.match(/<\w+/g)).toEqual(["<div", "<p"]);
});
