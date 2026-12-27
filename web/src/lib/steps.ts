// web/src/lib/steps.ts
// The API reports each agent step as a plain label (rag_pipeline/agent.py, pipeline.py); these read them back.

export type StepKind = "search" | "read" | "list" | "grep" | "graph" | "rewrite" | "write" | "other";

export function stepKind(label: string): StepKind {
  if (label.startsWith("Searching for /")) return "grep";
  if (label.startsWith("Searching")) return "search";
  if (label.startsWith("Reading")) return "read";
  if (label.startsWith("Listing")) return "list";
  if (label.startsWith("Finding callers") || label.startsWith("Finding references")) return "graph";
  if (label.startsWith("Rewriting")) return "rewrite";
  if (label.startsWith("Writing") || label.startsWith("Answering")) return "write";
  return "other";
}

/** One line for a finished run of steps, such as "Searched the code and read 2 files". */
export function stepSummary(labels: string[]): string {
  const read = new Set(
    labels.filter((label) => stepKind(label) === "read").map((label) => label.replace(/^Reading (.+?)( lines? \d.*)?$/, "$1")),
  );
  if (!read.size) return "Searched the code";
  return `Searched the code and read ${read.size} file${read.size === 1 ? "" : "s"}`;
}
