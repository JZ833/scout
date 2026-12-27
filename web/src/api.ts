import type { IndexedDocument, ResearchEvent } from "./types";

/** Split a byte stream into lines. A line, or even one letter, can arrive in pieces. */
export async function* readLines(body: ReadableStream<Uint8Array>): AsyncGenerator<string> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let rest = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      rest += done ? decoder.decode() : decoder.decode(value, { stream: true });
      const lines = rest.split("\n");
      rest = lines.pop() ?? "";
      for (const line of lines) if (line.trim()) yield line;
      if (done) break;
    }
    if (rest.trim()) yield rest;
  } finally {
    reader.cancel().catch(() => {});
  }
}

/** Ask a question and yield an event each time an agent finishes something. */
export async function* streamResearch(
  question: string,
  signal: AbortSignal,
): AsyncGenerator<ResearchEvent> {
  const response = await call("/research/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
    signal,
  });
  if (!response.body) throw new Error("The server sent an empty reply.");
  for await (const line of readLines(response.body)) yield JSON.parse(line) as ResearchEvent;
}

export async function listDocuments(): Promise<IndexedDocument[]> {
  return (await call("/documents")).json();
}

/** Re-read the documents folder on the server. */
export async function readFolder(): Promise<void> {
  await call("/ingest", { method: "POST" });
}

export async function upload(file: File): Promise<void> {
  const form = new FormData();
  form.append("file", file);
  await call("/upload", { method: "POST", body: form });
}

async function call(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    if (init?.signal?.aborted) throw error;
    throw new Error("Can't reach Scout. Is the server still running?");
  }
  if (!response.ok) throw new Error(await problem(response));
  return response;
}

async function problem(response: Response): Promise<string> {
  const detail = await response.json().then((body) => body.detail, () => null);
  return typeof detail === "string" ? detail : `The server answered with error ${response.status}.`;
}
