import { afterEach, expect, test, vi } from "vitest";
import { listDocuments, readLines, streamResearch } from "./api";

function body(...chunks: Uint8Array[]): ReadableStream<Uint8Array> {
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(chunk);
      controller.close();
    },
  });
}

async function collect<T>(items: AsyncIterable<T>): Promise<T[]> {
  const out: T[] = [];
  for await (const item of items) out.push(item);
  return out;
}

afterEach(() => vi.unstubAllGlobals());

test("lines survive being cut anywhere, even inside a letter", async () => {
  const bytes = new TextEncoder().encode('{"a":"café"}\n{"b":2}\n');
  for (let cut = 0; cut <= bytes.length; cut++) {
    expect(await collect(readLines(body(bytes.slice(0, cut), bytes.slice(cut))))).toEqual(['{"a":"café"}', '{"b":2}']);
  }
});

test("a last line without a line break still counts", async () => {
  expect(await collect(readLines(body(new TextEncoder().encode("one\ntwo"))))).toEqual(["one", "two"]);
});

test("events are parsed in order", async () => {
  const lines = '{"type":"plan","sub_questions":["a"]}\n{"type":"error","detail":"no"}\n';
  vi.stubGlobal("fetch", async () => new Response(lines));
  const events = await collect(streamResearch("why?", new AbortController().signal));
  expect(events.map((e) => e.type)).toEqual(["plan", "error"]);
});

test("the server's own explanation is shown", async () => {
  vi.stubGlobal("fetch", async () => Response.json({ detail: "Ollama call failed" }, { status: 503 }));
  await expect(listDocuments()).rejects.toThrow("Ollama call failed");
});

test("a server that isn't running gives a plain message", async () => {
  vi.stubGlobal("fetch", async () => { throw new TypeError("Failed to fetch"); });
  await expect(listDocuments()).rejects.toThrow("Can't reach Scout");
});
