import { expect, test } from "vitest";
import { type Action, describe as say, idle, type Run, update } from "./run";
import type { ResearchEvent, Result, Verdict } from "./types";

const good: Verdict = { claim: "Cats sleep [1].", citations: [1], status: "supported", reason: "" };
const bad: Verdict = { ...good, status: "unsupported" };
const source = { n: 1, id: "cats.md::0", source: "cats.md", text: "Cats sleep.", questions: [], orders: [], section: "" };
const result = (over: Partial<Result> = {}): Result => ({
  question: "q", sub_questions: ["a"], report: "Cats sleep [1].", verdicts: [good],
  sources: [source], revised: false, supported_share: 1, draft_supported_share: 1, ...over,
});

/** Play events one second apart. */
function play(...events: ResearchEvent[]): Run {
  const actions: Action[] = [
    { type: "start", question: "q", now: 0 },
    ...events.map((event, i): Action => ({ type: "event", event, now: (i + 1) * 1000 })),
  ];
  return actions.reduce(update, idle);
}

const toDraft: ResearchEvent[] = [
  { type: "plan", sub_questions: ["a", "b"] },
  { type: "sources", sources: [source] },
  { type: "draft", report: "Draft [1].", claims: 2 },
];

test("each event hands over to the next agent", () => {
  expect(play().agent).toBe("planner");
  expect(play(...toDraft.slice(0, 1)).agent).toBe("researcher");
  expect(play(...toDraft.slice(0, 2)).agent).toBe("writer");
  expect(play(...toDraft).agent).toBe("checker");
});

test("a clean run ends done, with time counted per agent", () => {
  const run = play(...toDraft, { type: "verdict", round: 1, verdict: good }, { type: "result", result: result() });
  expect(run.phase).toBe("done");
  expect(run.agent).toBeNull();
  expect(run.spent).toEqual({ planner: 1000, researcher: 1000, writer: 1000, checker: 2000 });
  expect(say(run, "writer")).toBe("First draft was fine");
});

test("the rewrite's verdicts never mix with the draft's", () => {
  const run = play(
    ...toDraft,
    { type: "verdict", round: 1, verdict: bad },
    { type: "fixing", problems: 1 },
    { type: "rewrite", claims: 3 },
    { type: "verdict", round: 2, verdict: good },
  );
  expect(run.verdicts).toEqual([bad]);
  expect(run.report).toBe("Draft [1].");
  expect(say(run, "checker")).toBe("Rewrite: 1 of 3 claims");
});

test("a rejected rewrite says the first draft was kept", () => {
  const run = play(...toDraft, { type: "fixing", problems: 1 }, { type: "result", result: result() });
  expect(say(run, "writer")).toBe("First draft kept");
});

test("an error stops the run and later events are ignored", () => {
  const run = play({ type: "error", detail: "Ollama call failed" }, { type: "result", result: result() });
  expect(run).toMatchObject({ phase: "failed", error: "Ollama call failed", agent: null });
});

test("a report with no claims is not shown as unfinished", () => {
  const run = play(...toDraft, { type: "result", result: result({ verdicts: [] }) });
  expect(say(run, "checker")).toBe("No claims to check");
});
