import type { ResearchEvent, Source, Verdict } from "./types";

export const AGENTS = ["planner", "researcher", "writer", "checker"] as const;
export type Agent = (typeof AGENTS)[number];

/** Everything the page knows about one question, built up event by event. */
export interface Run {
  phase: "idle" | "running" | "done" | "stopped" | "failed";
  question: string;
  agent: Agent | null; // who is working right now
  since: number; // when that agent started
  spent: Record<Agent, number>; // milliseconds each agent has used
  subQuestions: string[];
  sources: Source[];
  report: string;
  claims: number; // how many claims the checker has to check this round
  verdicts: Verdict[]; // for the report on screen
  problems: number | null; // set once the writer is asked to fix something
  rewriteChecked: number | null; // set once the rewrite is being checked
  revised: boolean;
  error: string;
}

export type Action =
  | { type: "start"; question: string; now: number }
  | { type: "event"; event: ResearchEvent; now: number }
  | { type: "stop"; now: number }
  | { type: "fail"; error: string; now: number };

export const idle: Run = {
  phase: "idle",
  question: "",
  agent: null,
  since: 0,
  spent: { planner: 0, researcher: 0, writer: 0, checker: 0 },
  subQuestions: [],
  sources: [],
  report: "",
  claims: 0,
  verdicts: [],
  problems: null,
  rewriteChecked: null,
  revised: false,
  error: "",
};

/** Give the time so far to the agent that was working, then hand over to the next. */
function handOver(run: Run, agent: Agent | null, now: number): Run {
  const spent = { ...run.spent };
  if (run.agent) spent[run.agent] += now - run.since;
  return { ...run, spent, agent, since: now };
}

export function update(run: Run, action: Action): Run {
  if (action.type === "start") {
    return { ...idle, phase: "running", question: action.question, agent: "planner", since: action.now };
  }
  // Anything that arrives after the end is ignored.
  if (run.phase !== "running") return run;
  if (action.type === "stop") return { ...handOver(run, null, action.now), phase: "stopped" };
  if (action.type === "fail") {
    return { ...handOver(run, null, action.now), phase: "failed", error: action.error };
  }

  const { event, now } = action;
  switch (event.type) {
    case "plan":
      return { ...handOver(run, "researcher", now), subQuestions: event.sub_questions };
    case "sources":
      return { ...handOver(run, "writer", now), sources: event.sources };
    case "draft":
      return { ...handOver(run, "checker", now), report: event.report, claims: event.claims };
    case "verdict":
      // The rewrite may be thrown away, so its verdicts only count, they don't show.
      return event.round === 1
        ? { ...run, verdicts: [...run.verdicts, event.verdict] }
        : { ...run, rewriteChecked: (run.rewriteChecked ?? 0) + 1 };
    case "fixing":
      return { ...handOver(run, "writer", now), problems: event.problems };
    case "rewrite":
      return { ...handOver(run, "checker", now), claims: event.claims, rewriteChecked: 0 };
    case "result":
      return {
        ...handOver(run, null, now),
        phase: "done",
        report: event.result.report,
        verdicts: event.result.verdicts,
        sources: event.result.sources,
        subQuestions: event.result.sub_questions,
        revised: event.result.revised,
      };
    case "error":
      return { ...handOver(run, null, now), phase: "failed", error: event.detail };
  }
}

const count = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

/** One short line per agent: what it is doing, or what it did. */
export function describe(run: Run, agent: Agent): string {
  const working = run.agent === agent;
  switch (agent) {
    case "planner":
      if (working) return "Splitting the question";
      return run.subQuestions.length ? count(run.subQuestions.length, "sub-question") : "";
    case "researcher":
      if (working) return "Searching your documents";
      return run.sources.length ? count(run.sources.length, "passage") : "";
    case "writer":
      if (working) return run.problems ? `Fixing ${count(run.problems, "problem")}` : "Writing the draft";
      if (!run.report) return "";
      if (run.phase !== "done") return "Draft written";
      if (run.revised) return "Rewrite kept";
      return run.problems ? "First draft kept" : "First draft was fine";
    case "checker": {
      if (working && run.rewriteChecked !== null) {
        return `Rewrite: ${run.rewriteChecked} of ${count(run.claims, "claim")}`;
      }
      if (working) return `${run.verdicts.length} of ${count(run.claims, "claim")}`;
      if (run.phase === "done" && !run.verdicts.length) return "No claims to check";
      return run.verdicts.length ? `${count(run.verdicts.length, "claim")} checked` : "";
    }
  }
}
