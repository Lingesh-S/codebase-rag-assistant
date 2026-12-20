// web/src/components/chat.tsx
"use client";

import { ArrowUp, Check, ChevronDown, Copy, MessageSquare, Square, User } from "lucide-react";
import { useEffect, useImperativeHandle, useRef, useState, type Ref } from "react";
import { Answer, sourceLabel } from "@/components/answer";
import { Steps } from "@/components/steps";
import { Button } from "@/components/ui/button";
import { Segmented } from "@/components/ui/segmented";
import { ApiError, request, streamChat, type ChatRequest, type Source, type Thread, type ThreadSummary } from "@/lib/api";

type Mode = ChatRequest["mode"];

type Turn = {
  question: string;
  steps: string[];
  answer: string;
  sources: Source[];
  model: string | null;
  error: string | null;
  running: boolean;
  mode: Mode | null; // null for turns reopened from a saved thread
  startedAt: number;
  elapsed: number | null; // seconds from sending the question to the end of the answer
};

const MODES: { value: Mode; label: string }[] = [
  { value: "agent", label: "Agent" },
  { value: "oneshot", label: "Quick" },
];

const IDEAS = ["What does this project do?", "Where does execution start?", "How are errors handled?"];

// Read only when a question is sent or finishes, never while rendering.
const clock = () => performance.now();

// threads is null when this API cannot save threads for us (sign-in needed, or it failed); the chat still works.
type SavedThreads = { threads: ThreadSummary[] | null; note: string | null };

async function fetchThreads(repoId: string): Promise<SavedThreads> {
  try {
    return { threads: await request<ThreadSummary[]>(`/repos/${repoId}/threads`), note: null };
  } catch (error) {
    return { threads: null, note: error instanceof ApiError && error.status === 401 ? "Sign in to save threads" : null };
  }
}

const blank = { steps: [], answer: "", sources: [], model: null, error: null, running: false, mode: null, startedAt: 0, elapsed: null };

/** A saved thread's messages as the turns this view shows: each question with the answer that followed it. */
function savedTurns(thread: Thread): Turn[] {
  const turns: Turn[] = [];
  for (const message of thread.messages) {
    if (message.role === "user") {
      turns.push({ ...blank, question: message.content });
    } else if (turns.length) {
      Object.assign(turns[turns.length - 1], { answer: message.content, sources: message.sources });
    }
  }
  return turns;
}

function CopyAnswer({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      aria-label={copied ? "Copied" : "Copy answer"}
      title={copied ? "Copied" : "Copy answer"}
      className="ml-auto rounded-md p-1 text-faint hover:bg-muted hover:text-foreground focus-visible:outline-2"
      onClick={() => {
        void navigator.clipboard?.writeText(text).then(() => {
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        });
      }}
    >
      {copied ? <Check aria-hidden className="size-3.5 text-ok" /> : <Copy aria-hidden className="size-3.5" />}
    </button>
  );
}

function SourceCards({ sources, onCite }: { sources: Source[]; onCite: (source: Source) => void }) {
  return (
    <section aria-label="Sources">
      <h4 className="mb-1.5 text-[0.6875rem] font-semibold tracking-wider text-faint uppercase">Sources</h4>
      <ol className="space-y-1">
        {sources.map((source) => (
          <li key={source.n}>
            <button
              type="button"
              className="source-card"
              title={sourceLabel(source)}
              onClick={() => onCite(source)}
            >
              <span className="cite-number">{source.n}</span>
              <span className="min-w-0 truncate">
                <span className="font-mono text-xs">{source.source}</span>
                {source.symbol ? <span className="ml-2 text-xs text-faint">{source.symbol}</span> : null}
              </span>
              <span className="ml-auto shrink-0 text-xs text-muted-foreground tabular-nums">
                {source.start_line === source.end_line ? source.start_line : `${source.start_line}–${source.end_line}`}
              </span>
            </button>
          </li>
        ))}
      </ol>
    </section>
  );
}

/** Lets the workspace send a question in, as quick-open does. */
export type ChatHandle = { ask: (question: string) => void };

type ChatProps = { repoId: string; onCite: (source: Source) => void; ref?: Ref<ChatHandle> };

export function Chat({ repoId, onCite, ref }: ChatProps) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [threads, setThreads] = useState<ThreadSummary[] | null>(null);
  const [threadNote, setThreadNote] = useState<string | null>(null);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<Mode>("agent");
  const abort = useRef<AbortController | null>(null);
  const log = useRef<HTMLDivElement>(null);
  const busy = turns.at(-1)?.running ?? false;

  useEffect(() => () => abort.current?.abort(), []);

  function showThreads(found: SavedThreads) {
    setThreads(found.threads);
    setThreadNote(found.note);
  }

  const loadThreads = async () => showThreads(await fetchThreads(repoId));

  useEffect(() => {
    let live = true;
    void fetchThreads(repoId).then((found) => {
      if (live) showThreads(found);
    });
    return () => {
      live = false;
    };
  }, [repoId]);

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
    const startedAt = clock();
    const fresh: Turn = { ...blank, question: text, running: true, mode, startedAt };
    setTurns((all) => [...all, fresh]);
    setQuestion("");
    const update = (change: (turn: Turn) => Partial<Turn>) =>
      setTurns((all) => all.map((turn, i) => (i === all.length - 1 ? { ...turn, ...change(turn) } : turn)));
    const finish = (change: Partial<Turn>) => update(() => ({ running: false, elapsed: (clock() - startedAt) / 1000, ...change }));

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
      finish({});
      if (threads !== null) void loadThreads();
    } catch (error) {
      const stopped = controller.signal.aborted;
      finish({ error: stopped ? "Stopped." : (error as Error).message });
    }
  }

  const submit = () => {
    if (question.trim() && !busy) void ask(question.trim());
  };

  useImperativeHandle(ref, () => ({
    ask: (text: string) => {
      if (text.trim() && !busy) void ask(text.trim());
    },
  }));

  return (
    <section aria-label="Chat" className="flex h-full min-h-0 flex-col">
      <div className="flex min-h-11 items-center gap-2 border-b px-3 py-2 text-sm">
        {threads !== null ? (
          <>
            <div className="relative min-w-0 flex-1">
              <select
                aria-label="Saved threads"
                className="w-full appearance-none truncate rounded-md border bg-panel-2 py-1 pr-7 pl-2.5 text-[0.8125rem] hover:border-input focus-visible:outline-2 disabled:opacity-60"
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
              <ChevronDown aria-hidden className="pointer-events-none absolute top-1/2 right-2 size-3.5 -translate-y-1/2 text-faint" />
            </div>
            {threadId ? (
              <Button variant="ghost" size="sm" disabled={busy} onClick={() => void openThread("")}>
                New
              </Button>
            ) : null}
          </>
        ) : (
          <p className="text-[0.8125rem] text-muted-foreground">{threadNote ?? "Conversation"}</p>
        )}
      </div>

      <div ref={log} className="min-h-0 flex-1 space-y-6 overflow-auto px-4 py-4" aria-live="polite">
        {turns.length === 0 ? (
          <div className="space-y-3 pt-2">
            <MessageSquare aria-hidden className="size-6 text-faint" strokeWidth={1.5} />
            <div>
              <h2 className="font-semibold">Ask about this code</h2>
              <p className="text-muted-foreground">Answers cite the lines they rest on. Click a citation to open them.</p>
            </div>
            <ul className="flex flex-wrap gap-2 pt-1">
              {IDEAS.map((idea) => (
                <li key={idea}>
                  <button type="button" className="chip" onClick={() => void ask(idea)}>
                    {idea}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ) : null}
        {turns.map((turn, i) => (
          <article key={i} className="space-y-3">
            <h3 className="flex items-start gap-2.5 font-medium whitespace-pre-wrap">
              <span aria-hidden className="mt-0.5 grid size-5 shrink-0 place-items-center rounded-full bg-muted text-muted-foreground">
                <User className="size-3" />
              </span>
              <span className="min-w-0">{turn.question}</span>
            </h3>
            {turn.steps.length ? <Steps labels={turn.steps} running={turn.running} /> : null}
            <Answer text={turn.answer} sources={turn.sources} onCite={onCite} />
            {turn.running && !turn.answer ? <p className="animate-pulse text-sm text-muted-foreground">Working…</p> : null}
            {turn.error ? (
              <p role="alert" className="rounded-md bg-destructive/10 px-2.5 py-1.5 text-sm text-destructive">
                {turn.error}
              </p>
            ) : null}
            {turn.sources.length ? <SourceCards sources={turn.sources} onCite={onCite} /> : null}
            {!turn.running && turn.answer ? (
              <footer className="flex items-center gap-2 text-xs text-faint">
                {turn.model ? <span className="badge font-mono">{turn.model}</span> : null}
                {turn.mode && turn.elapsed !== null ? (
                  <span className="tabular-nums">
                    {turn.mode === "agent" ? "Agent" : "Quick"} · {turn.elapsed.toFixed(1)} s
                  </span>
                ) : null}
                <CopyAnswer text={turn.answer} />
              </footer>
            ) : null}
          </article>
        ))}
      </div>

      <form
        className="border-t p-3"
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
      >
        <div className="rounded-xl border bg-panel-2 p-2 focus-within:border-primary focus-within:shadow-[0_0_0_3px_var(--primary-soft)]">
          <textarea
            aria-label="Question"
            placeholder={turns.length ? "Ask a follow-up…" : "Ask about the code…"}
            rows={2}
            className="block max-h-40 min-h-11 w-full resize-none bg-transparent px-1.5 py-1 outline-none placeholder:text-faint disabled:opacity-60"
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
          <div className="mt-1.5 flex items-center gap-2">
            <Segmented label="Answer mode" value={mode} options={MODES} onChange={setMode} disabled={busy} />
            <span className="ml-auto hidden text-[0.6875rem] text-faint sm:inline">Enter to send · Shift+Enter for a new line</span>
            {busy ? (
              <button type="button" aria-label="Stop" title="Stop" className="send-button" onClick={() => abort.current?.abort()}>
                <Square aria-hidden className="size-3 fill-current" />
              </button>
            ) : (
              <button type="submit" aria-label="Ask" title="Ask" className="send-button" disabled={!question.trim()}>
                <ArrowUp aria-hidden className="size-4" />
              </button>
            )}
          </div>
        </div>
      </form>
    </section>
  );
}
