// web/src/components/index-progress.tsx
import { Check, Circle, LoaderCircle } from "lucide-react";
import type { Job, Repo } from "@/lib/api";

// The stages the API reports, in order, with the short names shown here.
const STAGES = [
  ["Cloning", "Cloning"],
  ["Reading files", "Reading"],
  ["Splitting code", "Splitting"],
  ["Embedding", "Embedding"],
  ["Building code graph", "Code graph"],
  ["Building keyword index", "Keyword index"],
] as const;

type Props = { name: string; job: Job | null; kind?: Repo["kind"] };

/** An index job as a row of stages, the current one counted, under a progress bar. */
export function IndexProgress({ name, job, kind }: Props) {
  const current = job ? STAGES.findIndex(([stage]) => job.stage.startsWith(stage)) : -1;
  // Only GitHub repositories are cloned; a folder starts at Reading.
  const stages = STAGES.filter(([stage], i) => kind === "github" || stage !== "Cloning" || i === current);
  const counts = job?.total ? `${job.done} of ${job.total}` : null;

  return (
    <div role="status" className="rounded-lg border bg-panel p-4">
      <div className="flex items-baseline justify-between gap-3">
        <p className="min-w-0 truncate">
          {job ? "Indexing" : "Preparing"} <span className="font-mono text-[0.8125rem]">{name}</span>
        </p>
        {counts ? <span className="shrink-0 text-xs text-muted-foreground tabular-nums">{counts}</span> : null}
      </div>
      <ol className="mt-3 flex flex-wrap gap-x-4 gap-y-1.5 text-xs">
        {stages.map(([stage, label]) => {
          const at = STAGES.findIndex(([other]) => other === stage);
          const state = current < 0 || at > current ? "todo" : at < current ? "done" : "current";
          const Icon = state === "done" ? Check : state === "current" ? LoaderCircle : Circle;
          return (
            <li
              key={stage}
              data-state={state}
              className="flex items-center gap-1.5 text-faint data-[state=current]:text-foreground data-[state=done]:text-muted-foreground"
            >
              <Icon
                aria-hidden
                className={`size-3.5 ${state === "current" ? "animate-spin text-primary" : state === "done" ? "text-ok" : ""}`}
              />
              {label}
            </li>
          );
        })}
      </ol>
      <progress className="progress mt-3" max={job?.total || undefined} value={job?.total ? job.done : undefined} />
    </div>
  );
}
