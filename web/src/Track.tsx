import { useEffect, useState } from "react";
import { AGENTS, type Agent, describe, type Run } from "./run";

const NAMES: Record<Agent, string> = {
  planner: "Planner",
  researcher: "Researcher",
  writer: "Writer",
  checker: "Checker",
};
const JOBS: Record<Agent, string> = {
  planner: "Splits the question",
  researcher: "Finds passages",
  writer: "Drafts with citations",
  checker: "Tests every claim",
};

const seconds = (ms: number) => `${(ms / 1000).toFixed(1)} s`;

/** The four agents on one scale, with a pointer over whoever is working. */
export function Track({ run }: { run: Run }) {
  const now = useClock(run.phase === "running");
  const spent = (agent: Agent) =>
    run.spent[agent] + (run.agent === agent ? Math.max(0, now - run.since) : 0);
  const total = AGENTS.reduce((sum, agent) => sum + spent(agent), 0);
  const at = run.agent ? AGENTS.indexOf(run.agent) : run.phase === "done" ? AGENTS.length - 1 : 0;

  return (
    <section className="track" data-phase={run.phase} aria-label="Agents">
      <div className="scale" aria-hidden="true">
        <span className="pointer" style={{ left: `${((at + 0.5) / AGENTS.length) * 100}%` }} />
      </div>
      <ol>
        {AGENTS.map((agent) => (
          <li key={agent} data-state={run.agent === agent ? "working" : describe(run, agent) ? "finished" : "waiting"}>
            <h2>{NAMES[agent]}</h2>
            <p>{describe(run, agent) || JOBS[agent]}</p>
            <p className="time">{spent(agent) > 0 ? seconds(spent(agent)) : ""}</p>
          </li>
        ))}
      </ol>
      {run.phase !== "idle" && <p className="total">{seconds(total)} in total</p>}
      <p className="sr-only" role="status">
        {run.agent ? `${NAMES[run.agent]} is working` : run.phase === "done" ? "Report ready" : ""}
      </p>
    </section>
  );
}

function useClock(ticking: boolean): number {
  const [now, setNow] = useState(() => performance.now());
  useEffect(() => {
    if (!ticking) return;
    const timer = setInterval(() => setNow(performance.now()), 100);
    return () => clearInterval(timer);
  }, [ticking]);
  return now;
}
