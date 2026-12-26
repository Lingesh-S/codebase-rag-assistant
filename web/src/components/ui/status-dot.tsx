// web/src/components/ui/status-dot.tsx
import type { Repo } from "@/lib/api";

const LABELS: Record<Repo["status"], string> = {
  ready: "Ready",
  indexing: "Indexing",
  failed: "Index failed",
  not_indexed: "Not indexed",
};

/** A coloured dot for a repository's index state, with the state named for screen readers. */
export function StatusDot({ status }: { status: Repo["status"] }) {
  return (
    <span className="inline-flex shrink-0 items-center">
      <span aria-hidden data-status={status} className="status-dot" />
      <span className="sr-only">{LABELS[status]}</span>
    </span>
  );
}

export const statusLabel = (status: Repo["status"]) => LABELS[status];
