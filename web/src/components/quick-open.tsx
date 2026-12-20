// web/src/components/quick-open.tsx
"use client";

import { Dialog } from "@base-ui/react/dialog";
import { MessageSquare, Search } from "lucide-react";
import { useState } from "react";
import { languageColor } from "@/lib/languages";
import { matchFiles } from "@/lib/match";

type Row = { kind: "file"; path: string } | { kind: "ask"; text: string };

type Actions = { onOpenFile: (path: string) => void; onAsk: (question: string) => void; onClose: () => void };
type Props = Actions & { open: boolean; paths: string[] };

/** Ctrl K: type to find a file and open it, or send what was typed as a question. */
export function QuickOpen({ open, paths, onClose, ...actions }: Props) {
  return (
    <Dialog.Root open={open} onOpenChange={(next) => (next ? undefined : onClose())}>
      <Dialog.Portal>
        <Dialog.Backdrop className="fixed inset-0 z-40 bg-black/50" />
        <Dialog.Popup className="fixed top-[12vh] left-1/2 z-50 w-[min(36rem,calc(100vw-2rem))] -translate-x-1/2 overflow-hidden rounded-xl border bg-panel shadow-2xl outline-none">
          <Dialog.Title className="sr-only">Quick open</Dialog.Title>
          {open ? <Finder paths={paths} onClose={onClose} {...actions} /> : null}
        </Dialog.Popup>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

// Mounted each time the dialog opens, so it starts empty.
function Finder({ paths, onOpenFile, onAsk, onClose }: Actions & { paths: string[] }) {
  const [query, setQuery] = useState("");
  const [picked, setPicked] = useState(0);
  const text = query.trim();
  const rows: Row[] = [
    ...matchFiles(query, paths, 8).map((path) => ({ kind: "file" as const, path })),
    ...(text ? [{ kind: "ask" as const, text }] : []),
  ];
  const active = Math.min(picked, rows.length - 1);

  function act(row: Row | undefined) {
    if (!row) return;
    if (row.kind === "file") onOpenFile(row.path);
    else onAsk(row.text);
    onClose();
  }

  return (
    <>
      <div className="flex items-center gap-2.5 border-b px-3.5">
        <Search aria-hidden className="size-4 shrink-0 text-faint" />
        <input
          autoFocus
          role="combobox"
          aria-expanded="true"
          aria-controls="quick-open-list"
          aria-activedescendant={rows.length ? `quick-open-${active}` : undefined}
          aria-label="Find a file or ask a question"
          placeholder="Find a file, or type a question"
          className="min-w-0 flex-1 bg-transparent py-3 outline-none placeholder:text-faint"
          value={query}
          onChange={(event) => {
            setQuery(event.target.value);
            setPicked(0);
          }}
          onKeyDown={(event) => {
            if (event.key === "ArrowDown" || event.key === "ArrowUp") {
              event.preventDefault();
              const step = event.key === "ArrowDown" ? 1 : -1;
              setPicked((active + step + rows.length) % Math.max(rows.length, 1));
            } else if (event.key === "Enter" && !event.nativeEvent.isComposing) {
              event.preventDefault();
              act(rows[active]);
            }
          }}
        />
      </div>
      <ul id="quick-open-list" role="listbox" aria-label="Matches" className="max-h-80 overflow-auto p-1.5">
        {rows.map((row, i) => (
          <li
            key={row.kind === "file" ? row.path : "ask"}
            id={`quick-open-${i}`}
            role="option"
            aria-selected={i === active}
            onMouseMove={() => setPicked(i)}
            onClick={() => act(row)}
            className="flex cursor-pointer items-center gap-2.5 rounded-md px-2.5 py-1.5 text-[0.8125rem] text-muted-foreground aria-selected:bg-primary-soft aria-selected:text-foreground"
          >
            {row.kind === "file" ? (
              <>
                <span aria-hidden className="size-2 shrink-0 rounded-[3px]" style={{ background: languageColor(row.path) }} />
                <span className="truncate font-mono text-xs">{row.path}</span>
              </>
            ) : (
              <>
                <MessageSquare aria-hidden className="size-3.5 shrink-0 text-primary" />
                <span className="truncate">
                  Ask: <span className="text-foreground">{row.text}</span>
                </span>
              </>
            )}
          </li>
        ))}
        {!rows.length ? <li className="px-2.5 py-1.5 text-[0.8125rem] text-faint">Type to find a file or ask a question</li> : null}
      </ul>
      <p className="border-t px-3.5 py-2 text-[0.6875rem] text-faint">↑ ↓ to move · Enter to open · Esc to close</p>
    </>
  );
}
