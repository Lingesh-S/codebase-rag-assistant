// web/src/components/steps.tsx
"use client";

import {
  Check,
  ChevronRight,
  Circle,
  FileText,
  FolderTree,
  LoaderCircle,
  Network,
  PenLine,
  Regex,
  Search,
  Sparkles,
  type LucideIcon,
} from "lucide-react";
import { useState } from "react";
import { stepKind, stepSummary, type StepKind } from "@/lib/steps";

const ICONS: Record<StepKind, LucideIcon> = {
  search: Search,
  read: FileText,
  list: FolderTree,
  grep: Regex,
  graph: Network,
  rewrite: PenLine,
  write: Sparkles,
  other: Circle,
};

/** The agent's steps: open while it works, folded into one summary line once the answer is done. */
export function Steps({ labels, running }: { labels: string[]; running: boolean }) {
  const [toggled, setToggled] = useState<boolean | null>(null);
  const open = toggled ?? running;
  const heading = running ? labels.at(-1) : stepSummary(labels);

  return (
    <div className="rounded-lg border bg-panel-2 text-xs">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setToggled(!open)}
        className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-muted-foreground hover:text-foreground focus-visible:outline-2"
      >
        <ChevronRight aria-hidden className={`size-3.5 shrink-0 text-faint transition-transform ${open ? "rotate-90" : ""}`} />
        {running ? (
          <LoaderCircle aria-hidden className="size-3.5 shrink-0 animate-spin text-primary" />
        ) : (
          <Check aria-hidden className="size-3.5 shrink-0 text-ok" />
        )}
        <span className="truncate">{heading}</span>
        <span className="ml-auto shrink-0 text-faint tabular-nums">
          {labels.length} step{labels.length === 1 ? "" : "s"}
        </span>
      </button>
      {open ? (
        <ol aria-label="Steps" className="space-y-0.5 px-2.5 pb-2 pl-8">
          {labels.map((label, i) => {
            const Icon = ICONS[stepKind(label)];
            return (
              <li key={i} className="flex items-center gap-2 text-muted-foreground">
                <Icon aria-hidden className="size-3.5 shrink-0 text-faint" />
                <span className="step">{label}</span>
              </li>
            );
          })}
        </ol>
      ) : null}
    </div>
  );
}
