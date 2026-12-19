// web/src/components/chat.tsx
"use client";

import { useEffect, useRef, useState } from "react";
import { Answer, sourceLabel } from "@/components/answer";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { ApiError, request, streamChat, type ChatRequest, type Source, type Thread, type ThreadSummary } from "@/lib/api";

type Turn = {
  question: string;
  steps: string[];
  answer: string;
  sources: Source[];
  model: string | null;
  error: string | null;
  running: boolean;
};

/** A saved thread's messages as the turns this view shows: each question with the answer that followed it. */
function savedTurns(thread: Thread): Turn[] {
  const turns: Turn[] = [];
  for (const message of thread.messages) {
    if (message.role === "user") {
      turns.push({ question: message.content, steps: [], answer: "", sources: [], model: null, error: null, running: false });
    } else if (turns.length) {
      Object.assign(turns[turns.length - 1], { answer: message.content, sources: message.sources });
    }
  }
  return turns;
}

export function Chat({ repoId, onCite }: { repoId: string; onCite: (source: Source) => void }) {
  const [turns, setTurns] = useState<Turn[]>([]);
  // null: this API cannot save threads for us (sign-in needed, or it failed); the chat still works.
  const [threads, setThreads] = useState<ThreadSummary[] | null>(null);
  const [threadNote, setThreadNote] = useState<string | null>(null);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<ChatRequest["mode"]>("agent");
  const abort = useRef<AbortController | null>(null);
  const log = useRef<HTMLDivElement>(null);
  const busy = turns.at(-1)?.running ?? false;

  useEffect(() => () => abort.current?.abort(), []);

  async function loadThreads() {
    try {
      setThreads(await request<ThreadSummary[]>(`/repos/${repoId}/threads`));
      setThreadNote(null);
    } catch (error) {
      setThreads(null);
      setThreadNote(error instanceof ApiError && error.status === 401 ? "Sign in to save threads" : null);
    }
  }

  useEffect(() => {
    void loadThreads();
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once per repo; the Chat is keyed by repo
  }, []);

  async function openThread(id: string) {
    abort.current?.abort();
    if (!id) {
      setThreadId(null);
      setTurns([]);
      return;
    }
    try {
      const thread = await request<Thread>(`/threads/${id}`);
      setThreadId(thread.id);
      setTurns(savedTurns(thread));
    } catch (error) {
      setThreadNote((error as Error).message);
    }
  }

  /** The thread this question is saved in, started on the first question of a new conversation. */
  async function currentThread(text: string): Promise<string | undefined> {
    if (threadId) return threadId;
    if (threads === null) return undefined;
    try {
      const thread = await request<Thread>(`/repos/${repoId}/threads`, {});
      // List it straight away, titled by its question, so the picker names the conversation while it streams.
      const summary = { id: thread.id, title: text.split("\n")[0], message_count: 0, updated_at: "" };
      setThreads((all) => [summary, ...(all ?? [])]);
      setThreadId(thread.id);
      return thread.id;
    } catch {
      return undefined; // answering matters more than saving
    }
  }

  // Follow the answer as it grows, unless the reader has scrolled up to look at something.
  useEffect(() => {
    const box = log.current;
    if (box && box.scrollHeight - box.scrollTop - box.clientHeight < 160) box.scrollTop = box.scrollHeight;
  }, [turns]);

  async function ask(text: string) {
    const history = turns
      .filter((turn) => turn.answer && !turn.error)
      .flatMap((turn) => [
        { role: "user" as const, content: turn.question },
        { role: "assistant" as const, content: turn.answer },
      ]);
    const fresh: Turn = { question: text, steps: [], answer: "", sources: [], model: null, error: null, running: true };
    setTurns((all) => [...all, fresh]);
    setQuestion("");
    const update = (change: (turn: Turn) => Partial<Turn>) =>
      setTurns((all) => all.map((turn, i) => (i === all.length - 1 ? { ...turn, ...change(turn) } : turn)));

    const controller = new AbortController();
    abort.current = controller;
    try {
      const thread_id = await currentThread(text);
      for await (const event of streamChat(repoId, { question: text, history, mode, thread_id }, controller.signal)) {
        if (event.event === "step") update((turn) => ({ steps: [...turn.steps, event.data.label] }));
        else if (event.event === "sources") update(() => ({ sources: event.data.sources }));
        else if (event.event === "token") update((turn) => ({ answer: turn.answer + event.data.text }));
        else if (event.event === "done") update(() => ({ model: event.data.model }));
      }
      update(() => ({ running: false }));
      if (threads !== null) void loadThreads();
    } catch (error) {
      const stopped = controller.signal.aborted;
      update(() => ({ running: false, error: stopped ? "Stopped." : (error as Error).message }));
    }
  }

  const submit = () => {
    if (question.trim() && !busy) void ask(question.trim());
  };

  return (
    <section aria-label="Chat" className="flex h-full min-h-0 flex-col">
      <div className="flex items-center gap-2 px-4 pt-3 text-sm">
        {threads !== null ? (
          <>
            <select
              aria-label="Saved threads"
              className="min-w-0 flex-1 truncate rounded-md border border-border bg-background px-2 py-1"
              value={threadId ?? ""}
              disabled={busy}
              onChange={(event) => void openThread(event.target.value)}
            >
              <option value="">New conversation</option>
              {threads.map((thread) => (
                <option key={thread.id} value={thread.id}>
                  {thread.title || "Untitled"}
                </option>
              ))}
            </select>
            {threadId ? (
              <Button variant="ghost" size="sm" disabled={busy} onClick={() => void openThread("")}>
                New
              </Button>
            ) : null}
          </>
        ) : threadNote ? (
          <p className="text-muted-foreground">{threadNote}</p>
        ) : null}
      </div>
      <div ref={log} className="min-h-0 flex-1 space-y-7 overflow-auto px-4 py-4" aria-live="polite">
        {turns.length === 0 ? (
          <div className="space-y-2 text-muted-foreground">
            <h2 className="text-base font-semibold text-foreground">Ask about this code</h2>
            <p>Answers cite the lines they rest on. Click a citation to open them.</p>
            <ul className="space-y-1 pt-1">
              {["What does this project do?", "Where does execution start?", "How are errors handled?"].map((idea) => (
                <li key={idea}>
                  <button type="button" className="suggestion" onClick={() => void ask(idea)}>
                    {idea}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ) : null}
        {turns.map((turn, i) => (
          <article key={i} className="space-y-3">
            <h3 className="rounded-lg bg-muted px-3 py-2 font-medium whitespace-pre-wrap">{turn.question}</h3>
            {turn.steps.length ? (
              <ul aria-label="Steps" className="space-y-0.5 text-sm text-muted-foreground">
                {turn.steps.map((step, j) => (
                  <li key={j} className="step">
                    {step}
                  </li>
                ))}
              </ul>
            ) : null}
            <Answer text={turn.answer} sources={turn.sources} onCite={onCite} />
            {turn.running && !turn.answer ? <p className="animate-pulse text-sm text-muted-foreground">Working…</p> : null}
            {turn.error ? (
              <p role="alert" className="text-sm text-destructive">
                {turn.error}
              </p>
            ) : null}
            {turn.sources.length ? (
              <ol aria-label="Sources" className="space-y-0.5">
                {turn.sources.map((source) => (
                  <li key={source.n}>
                    <button type="button" className="source-row" title={sourceLabel(source)} onClick={() => onCite(source)}>
                      <span className="cite-number">{source.n}</span>
                      <span className="truncate">{source.source}</span>
                      <span className="shrink-0 text-muted-foreground">
                        {source.start_line}–{source.end_line}
                      </span>
                    </button>
                  </li>
                ))}
              </ol>
            ) : null}
            {turn.model ? <p className="text-xs text-muted-foreground">Answered by {turn.model}</p> : null}
          </article>
        ))}
      </div>

      <form
        className="space-y-2 p-3"
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
      >
        <Textarea
          aria-label="Question"
          placeholder="Ask about the code"
          className="max-h-40 min-h-16 resize-none bg-background"
          value={question}
          disabled={busy}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              submit();
            }
          }}
        />
        <div className="flex items-center justify-between gap-2">
          <label className="flex items-center gap-2 text-sm text-muted-foreground">
            <input type="checkbox" checked={mode === "agent"} onChange={(e) => setMode(e.target.checked ? "agent" : "oneshot")} />
            Let the model explore files
          </label>
          {busy ? (
            <Button type="button" variant="outline" onClick={() => abort.current?.abort()}>
              Stop
            </Button>
          ) : (
            <Button type="submit" disabled={!question.trim()}>
              Ask
            </Button>
          )}
        </div>
      </form>
    </section>
  );
}
