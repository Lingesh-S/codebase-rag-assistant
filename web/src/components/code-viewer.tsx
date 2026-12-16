// web/src/components/code-viewer.tsx
"use client";

import { useEffect, useRef, useState } from "react";
import { request, type FileContent } from "@/lib/api";
import { highlight, type HighlightedLine } from "@/lib/highlight";

// key changes on every click, so asking for the same lines again scrolls back to them
export type Target = { path: string; start?: number; end?: number; key: number };

type Loaded = { path: string; lines: HighlightedLine[] } | { path: string; error: string };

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
        if (!stale) setLoaded({ path, lines });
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
    return <p className="empty">Pick a file from the tree, or click a citation to jump to the lines behind it.</p>;
  }

  const { start, end } = target;
  return (
    <div className="flex h-full min-h-0 flex-col">
      <header className="flex items-baseline justify-between gap-3 px-4 py-2.5">
        <h2 className="truncate text-sm font-semibold" title={target.path}>
          {target.path}
        </h2>
        {start ? (
          <span className="shrink-0 text-sm text-muted-foreground">
            Lines {start}–{end}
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
        <ol className="code min-h-0 flex-1 overflow-auto pb-10">
          {ready.lines.map((tokens, i) => {
            const number = i + 1;
            const cited = start !== undefined && number >= start && number <= (end ?? start);
            return (
              <li
                key={number}
                ref={number === start ? firstCited : undefined}
                data-line={number}
                data-cited={cited || undefined}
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
