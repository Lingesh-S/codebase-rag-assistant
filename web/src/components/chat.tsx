// web/src/components/chat.tsx
"use client";

import { useEffect, useRef, useState } from "react";
import { Answer, sourceLabel } from "@/components/answer";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { streamChat, type ChatRequest, type Source } from "@/lib/api";

type Turn = {
  question: string;
  steps: string[];
  answer: string;
  sources: Source[];
  model: string | null;
  error: string | null;
  running: boolean;
};

export function Chat({ repoId, onCite }: { repoId: string; onCite: (source: Source) => void }) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<ChatRequest["mode"]>("agent");
  const abort = useRef<AbortController | null>(null);
  const log = useRef<HTMLDivElement>(null);
  const busy = turns.at(-1)?.running ?? false;

  useEffect(() => () => abort.current?.abort(), []);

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
      for await (const event of streamChat(repoId, { question: text, history, mode }, controller.signal)) {
        if (event.event === "step") update((turn) => ({ steps: [...turn.steps, event.data.label] }));
        else if (event.event === "sources") update(() => ({ sources: event.data.sources }));
        else if (event.event === "token") update((turn) => ({ answer: turn.answer + event.data.text }));
        else if (event.event === "done") update(() => ({ model: event.data.model }));
      }
      update(() => ({ running: false }));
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
