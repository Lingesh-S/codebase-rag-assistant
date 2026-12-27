// web/src/components/start-page.tsx
"use client";

import { Code, Search } from "lucide-react";
import { Account } from "@/components/account";
import { Brand } from "@/components/brand";
import { IndexProgress } from "@/components/index-progress";
import { StatusDot, statusLabel } from "@/components/ui/status-dot";
import type { Job, Repo } from "@/lib/api";

const EXAMPLE_REPO = ["pallets/itsdangerous", "https://github.com/pallets/itsdangerous"] as const;

const HOW = [
  ["Index", "GPU embeddings; only changed files are indexed again"],
  ["Search and read", "The agent searches, opens files and follows calls"],
  ["Cited answer", "Each claim links to the lines it came from"],
] as const;

export type Progress = { name: string; job: Job | null; kind?: Repo["kind"] };

type Props = {
  repos: Repo[];
  folder?: string | null; // the only folder the API may index, as in the Compose deploy
  input: string;
  onInput: (value: string) => void;
  onSubmit: () => void;
  onTry: (value: string) => void;
  onOpenRepo: (repo: Repo) => void;
  progress: Progress | null;
  error: string | null;
};

export function repoSize(repo: Repo): string | null {
  const files = repo.stats?.total_files;
  const chunks = repo.stats?.total_chunks;
  return files === undefined || chunks === undefined ? null : `${files} files · ${chunks} chunks`;
}

// Shown on a card with no index size yet; the dot already names the state for screen readers.
const NO_SIZE: Record<Repo["status"], string> = {
  ready: "Indexed",
  indexing: "Indexing…",
  failed: "Last index failed; open to retry",
  not_indexed: "Not indexed yet",
};

export function StartPage({ repos, folder, input, onInput, onSubmit, onTry, onOpenRepo, progress, error }: Props) {
  const busy = Boolean(progress);
  const local = folder || "sample_codebase";
  const examples = [EXAMPLE_REPO, [local, local]] as const;
  return (
    <div className="flex min-h-dvh flex-col">
      <header className="flex h-12 items-center gap-3 border-b bg-panel px-4">
        <Brand />
        <div className="ml-auto">
          <Account />
        </div>
      </header>

      <main className="start-hero flex-1 px-4 pt-16 pb-12 sm:pt-20">
        <div className="mx-auto w-full max-w-3xl">
          <p className="inline-flex items-center gap-2 rounded-full border bg-panel px-3 py-1 text-xs text-muted-foreground">
            <Code aria-hidden className="size-3.5" /> Repo intelligence that runs on your machine
          </p>
          <h1 className="mt-5 text-4xl leading-[1.1] font-semibold tracking-tight text-balance sm:text-5xl">
            Ask your codebase.
            <span className="block text-muted-foreground">Every answer cites the exact lines.</span>
          </h1>

          <form
            className="mt-8 flex items-center gap-3 rounded-xl border border-input bg-panel py-2 pr-2 pl-4 shadow-[0_0_0_4px_var(--primary-soft)] focus-within:border-primary"
            onSubmit={(event) => {
              event.preventDefault();
              if (input.trim() && !busy) onSubmit();
            }}
          >
            <Search aria-hidden className="size-4 shrink-0 text-faint" />
            <input
              aria-label="Folder path or GitHub URL"
              placeholder="Paste a GitHub URL or a folder path"
              className="min-w-0 flex-1 bg-transparent py-1.5 text-base outline-none placeholder:text-faint"
              value={input}
              onChange={(event) => onInput(event.target.value)}
            />
            <button
              type="submit"
              aria-label="Open repository"
              disabled={!input.trim() || busy}
              className="rounded-lg bg-primary px-4 py-1.5 font-medium text-primary-foreground transition-opacity hover:opacity-90 focus-visible:outline-2 focus-visible:outline-offset-2 disabled:opacity-50"
            >
              Open
            </button>
          </form>

          <div className="mt-3 flex flex-wrap items-center gap-2 text-sm text-faint">
            Try
            {examples.map(([label, value]) => (
              <button
                key={label}
                type="button"
                disabled={busy}
                onClick={() => onTry(value)}
                className="rounded-full border bg-panel px-2.5 py-0.5 font-mono text-xs text-muted-foreground hover:text-foreground focus-visible:outline-2"
              >
                {label}
              </button>
            ))}
          </div>

          <div className="mt-6 space-y-3" aria-live="polite">
            {progress ? <IndexProgress name={progress.name} job={progress.job} kind={progress.kind} /> : null}
            {error ? (
              <p role="alert" className="rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2 text-sm text-destructive">
                {error}
              </p>
            ) : null}
          </div>

          {repos.length ? (
            <section className="mt-10" aria-labelledby="recent">
              <h2 id="recent" className="mb-2 text-xs font-semibold tracking-wider text-faint uppercase">
                Recent
              </h2>
              <ul className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
                {repos.map((repo) => (
                  <li key={repo.id}>
                    <button
                      type="button"
                      disabled={busy}
                      aria-label={`${repo.name}, ${statusLabel(repo.status)}, ${repoSize(repo) ?? NO_SIZE[repo.status]}`}
                      onClick={() => onOpenRepo(repo)}
                      className="group flex h-full w-full flex-col gap-1 rounded-lg border bg-panel p-3 text-left transition-colors hover:border-input focus-visible:outline-2 disabled:opacity-60"
                    >
                      <span className="flex min-w-0 items-center gap-2 font-medium">
                        <StatusDot status={repo.status} />
                        <span className="truncate">{repo.name}</span>
                        {repo.kind === "github" ? <span className="badge ml-auto">{repo.private ? "Private" : "GitHub"}</span> : null}
                      </span>
                      <span className="truncate font-mono text-xs text-faint" title={repo.location}>
                        {repo.location}
                      </span>
                      <span className="mt-1 text-xs text-muted-foreground">
                        {repoSize(repo) ?? NO_SIZE[repo.status]}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          ) : null}

          <ol className="mt-12 grid gap-4 sm:grid-cols-3">
            {HOW.map(([title, text], i) => (
              <li key={title} className="border-t pt-3 text-sm text-muted-foreground">
                <span className="font-mono text-xs text-primary">0{i + 1}</span>
                <b className="mt-0.5 block font-semibold text-foreground">{title}</b>
                {text}
              </li>
            ))}
          </ol>
        </div>
      </main>
    </div>
  );
}
