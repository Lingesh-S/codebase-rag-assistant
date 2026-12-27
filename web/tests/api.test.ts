import { describe, expect, it, vi } from "vitest";
import { ApiError, parseSse, request, streamChat } from "@/lib/api";

function body(...parts: string[]) {
  const encoder = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(controller) {
      parts.forEach((part) => controller.enqueue(encoder.encode(part)));
      controller.close();
    },
  });
}

async function collect(stream: ReadableStream<Uint8Array>) {
  const events = [];
  for await (const event of parseSse(stream)) events.push(event);
  return events;
}

describe("parseSse", () => {
  it("joins events split across network chunks and ignores ping comments", async () => {
    const events = await collect(
      body(": ping\n\nevent: st", 'ep\ndata: {"label":"Searching"}\n', '\nevent: token\r\ndata: {"text":"hi"}\r\n\r\n'),
    );
    expect(events).toEqual([
      { event: "step", data: { label: "Searching" } },
      { event: "token", data: { text: "hi" } },
    ]);
  });
});

describe("request", () => {
  it("raises the API's detail message", async () => {
    vi.stubGlobal("fetch", async () => new Response('{"detail":"Folder not found: x"}', { status: 400 }));
    await expect(request("/repos")).rejects.toThrow(new ApiError("Folder not found: x", 400));
    vi.unstubAllGlobals();
  });
});

describe("streamChat", () => {
  it("fails when the stream stops before done", async () => {
    vi.stubGlobal("fetch", async () => new Response(body('event: token\ndata: {"text":"a"}\n\n')));
    const run = async () => {
      for await (const event of streamChat("r", { question: "q", history: [], mode: "agent" })) void event;
    };
    await expect(run()).rejects.toThrow("ended before it was done");
    vi.unstubAllGlobals();
  });
});
