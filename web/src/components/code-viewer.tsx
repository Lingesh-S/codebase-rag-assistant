// web/src/components/code-viewer.tsx
"use client";

import { ChevronRight, FileText } from "lucide-react";
import { Fragment, useEffect, useRef, useState } from "react";
import { request, type FileContent } from "@/lib/api";
import { highlight, type HighlightedLine } from "@/lib/highlight";

// key changes on every click, so asking for the same lines again scrolls back to them;
// cite is the answer's source number when the lines were opened from a citation
export type Target = { path: string; start?: number; end?: number; cite?: number; key: number };

type Loaded = { path: string; language: string; lines: HighlightedLine[] } | { path: string; error: string };

function lineRange(start: number, end?: number): string {
  return end && end !== start ? `lines ${start}–${end}` : `line ${start}`;
}

export function CodeViewer({ repoId, target }: { repoId: string; target: Target | null }) {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const firstCited = useRef<HTMLLIElement>(null);
  const path = target?.path;

  useEffect(() => {
    if (!path) return;
    let stale = false;
    request<FileContent>(`/repos/${repoId}/file?path=${encodeURIComponent(path)}`)
      .then(async (file) => {
        const lines = await highlight(file.content.replace(/\n$/, ""), file.language);
        if (!stale) setLoaded({ path, language: file.language, lines });
      })
      .catch((error: Error) => {
        if (!stale) setLoaded({ path, error: error.message });
      });
    return () => {
      stale = true;
    };
  }, [repoId, path]);

  const ready = loaded && loaded.path === path ? loaded : null;

  useEffect(() => {
    firstCited.current?.scrollIntoView({ block: "center" });
  }, [ready, target?.key]);

  if (!target) {
    return (
      <div className="grid h-full place-items-center p-8">
        <div className="max-w-xs space-y-3 text-center text-sm text-muted-foreground">
          <FileText aria-hidden className="mx-auto size-8 text-faint" strokeWidth={1.5} />
          <p className="font-medium text-foreground">No file open</p>
          <p>
            Pick a file from the tree, press <kbd className="kbd">Ctrl K</kbd> to find one, or click a citation in an answer to
            jump to the lines behind it.
          </p>
        </div>
      </div>
    );
  }

  const { start, end, cite } = target;
  const parts = target.path.split("/");
  return (
    <div className="flex h-full min-h-0 flex-col">
      <header className="flex min-h-11 items-center gap-3 border-b px-4 py-2">
        <h2 className="flex min-w-0 flex-1 items-center gap-1 truncate text-[0.8125rem] text-muted-foreground" title={target.path}>
          {parts.map((part, i) => (
            <Fragment key={i}>
              {i ? <ChevronRight aria-hidden className="size-3 shrink-0 text-faint" /> : null}
              <span className={i === parts.length - 1 ? "truncate font-semibold text-foreground" : "shrink-0"}>{part}</span>
            </Fragment>
          ))}
          {ready && "lines" in ready ? (
            <span className="ml-2 hidden shrink-0 text-xs text-faint sm:inline">
              {ready.language} · {ready.lines.length} lines
            </span>
          ) : null}
        </h2>
        {start ? (
          <span className={cite ? "pill-accent" : "shrink-0 text-xs text-muted-foreground"}>
            {cite ? `Showing source ${cite} · ${lineRange(start, end)}` : `Lines ${start}–${end ?? start}`}
          </span>
        ) : null}
      </header>
      {!ready ? (
        <p className="empty">Opening {target.path}…</p>
      ) : "error" in ready ? (
        <p role="alert" className="empty text-destructive">
          {ready.error}
        </p>
      ) : (
        <ol className="code min-h-0 flex-1 overflow-auto pt-2 pb-10">
          {ready.lines.map((tokens, i) => {
            const number = i + 1;
            const cited = start !== undefined && number >= start && number <= (end ?? start);
            return (
              <li
                key={number}
                ref={number === start ? firstCited : undefined}
                data-line={number}
                data-cited={cited || undefined}
                data-cite-mark={cite && number === start ? cite : undefined}
              >
                <code>
                  {tokens.map((token, j) => (
                    <span key={j} style={token.style}>
                      {token.text}
                    </span>
                  ))}
                </code>
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}
