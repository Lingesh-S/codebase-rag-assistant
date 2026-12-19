// web/src/lib/api.ts
// Everything goes through /api on this server, which forwards to the Python API (see app/api).

export type Repo = {
  id: string;
  name: string;
  kind: "folder" | "github";
  location: string;
  status: "not_indexed" | "indexing" | "ready" | "failed";
  stats: Record<string, number> | null;
  job_id: string | null;
  private?: boolean;
};

export type User = { login: string; name: string | null; avatar_url: string };
export type Me = { configured: boolean; user: User | null };

export type ThreadSummary = { id: string; title: string; message_count: number; updated_at: string };
export type SavedMessage = { role: "user" | "assistant"; content: string; sources: Source[] };
export type Thread = { id: string; title: string; messages: SavedMessage[] };

export type Job = {
  id: string;
  status: "queued" | "running" | "done" | "failed";
  stage: string;
  done: number;
  total: number;
  error: string | null;
};

/** What POST /repos expects for whatever was typed: a GitHub address or a folder on the API's machine. */
export function repoSource(input: string): { path: string } | { github_url: string } {
  const value = input.trim().replace(/^"(.*)"$/, "$1"); // Windows "Copy as path" adds quotes
  const github = /^(?:https?:\/\/)?(?:www\.)?github\.com\//i;
  return github.test(value) ? { github_url: value.startsWith("http") ? value : `https://${value}` } : { path: value };
}

export type RepoFile = { path: string; language: string };
export type FileContent = RepoFile & { content: string };

export type Source = {
  n: number;
  source: string;
  start_line: number;
  end_line: number;
  symbol: string;
  language: string;
  code: string;
};

export type ChatRequest = {
  question: string;
  history: { role: "user" | "assistant"; content: string }[];
  mode: "agent" | "oneshot";
  thread_id?: string;
};

export type ChatEvent =
  | { event: "step"; data: { label: string } }
  | { event: "sources"; data: { sources: Source[] } }
  | { event: "token"; data: { text: string } }
  | { event: "done"; data: { provider: string; model: string | null } }
  | { event: "error"; data: { message: string } };

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
  }
}

async function failure(response: Response): Promise<ApiError> {
  const detail = await response
    .json()
    .then((body) => body.detail)
    .catch(() => null);
  return new ApiError(typeof detail === "string" ? detail : `The request failed (HTTP ${response.status})`, response.status);
}

export async function request<T>(path: string, body?: unknown, method?: string): Promise<T> {
  const response = await fetch(`/api${path}`, {
    method: method ?? (body === undefined ? "GET" : "POST"),
    headers: body === undefined ? undefined : { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) throw await failure(response);
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export async function* parseSse(stream: ReadableStream<Uint8Array>): AsyncGenerator<{ event: string; data: unknown }> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let event = "message";
  let data: string[] = [];
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      for (const raw of lines) {
        const line = raw.replace(/\r$/, "");
        if (!line) {
          if (data.length) yield { event, data: JSON.parse(data.join("\n")) };
          event = "message";
          data = [];
        } else if (line.startsWith("event:")) {
          event = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          data.push(line.slice(5).replace(/^ /, ""));
        }
      }
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

export async function* streamChat(repoId: string, body: ChatRequest, signal?: AbortSignal): AsyncGenerator<ChatEvent> {
  const response = await fetch(`/api/repos/${repoId}/chat`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok || !response.body) throw await failure(response);
  for await (const message of parseSse(response.body)) {
    const chat = message as ChatEvent;
    if (chat.event === "error") throw new ApiError(chat.data.message);
    yield chat;
    if (chat.event === "done") return;
  }
  throw new ApiError("The answer stream ended before it was done");
}
