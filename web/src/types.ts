// The shapes the API sends. Keep in step with app/main.py and app/research.py.

export type Status = "supported" | "unsupported" | "uncited" | "bad_citation" | "unchecked";

export interface Verdict {
  claim: string;
  citations: number[];
  status: Status;
  reason: string;
}

export interface Source {
  n: number;
  id: string;
  source: string;
  text: string;
  questions: string[];
  orders: string[]; // sentences that look like orders to an AI, kept from the model
  section: string; // the headings the passage starts under, "" if none
}

export interface Result {
  question: string;
  sub_questions: string[];
  report: string;
  verdicts: Verdict[];
  sources: Source[];
  revised: boolean;
  supported_share: number | null;
  draft_supported_share: number | null;
}

export type ResearchEvent =
  | { type: "plan"; sub_questions: string[] }
  | { type: "sources"; sources: Source[] }
  | { type: "draft"; report: string; claims: number }
  | { type: "verdict"; round: 1 | 2; verdict: Verdict }
  | { type: "fixing"; problems: number }
  | { type: "rewrite"; claims: number }
  | { type: "result"; result: Result }
  | { type: "error"; detail: string };

export interface IndexedDocument {
  name: string;
  passages: number;
}
