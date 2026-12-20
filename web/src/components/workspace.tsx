// web/src/components/workspace.tsx
"use client";

import { useEffect, useState } from "react";
import { Account } from "@/components/account";
import { Chat } from "@/components/chat";
import { CodeViewer, type Target } from "@/components/code-viewer";
import { FileTree } from "@/components/file-tree";
import { StartPage, type Progress } from "@/components/start-page";
import { Button } from "@/components/ui/button";
import { repoSource, request, type Job, type Repo, type RepoFile, type Source } from "@/lib/api";

type Pane = "files" | "code" | "chat";

const POLL_MS = 600;

async function waitForJob(job: Job, onProgress: (job: Job) => void): Promise<void> {
  while (job.status === "queued" || job.status === "running") {
    onProgress(job);
    await new Promise((resolve) => setTimeout(resolve, POLL_MS));
    job = await request<Job>(`/jobs/${job.id}`);
  }
  if (job.status === "failed") throw new Error(job.error ?? "Indexing failed");
}

export function Workspace() {
  const [repos, setRepos] = useState<Repo[]>([]);
  const [open, setOpen] = useState<{ repo: Repo; files: RepoFile[] } | null>(null);
  const [input, setInput] = useState("");
  const [progress, setProgress] = useState<Progress | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [target, setTarget] = useState<Target | null>(null);
  const [pane, setPane] = useState<Pane>("chat");

  useEffect(() => {
    request<Repo[]>("/repos", undefined, "GET")
      .then(setRepos)
      .catch((problem: Error) => setError(problem.message));
  }, []);

  /** Indexes the repo if needed (or again when asked), then loads its file list. */
  async function show(repo: Repo, reindex = false) {
    setError(null);
    setProgress({ name: repo.name, job: null, kind: repo.kind });
    try {
      if (reindex || repo.status !== "ready") {
        const job = await request<Job>(`/repos/${repo.id}/index`, undefined, "POST");
        await waitForJob(job, (latest) => setProgress({ name: repo.name, job: latest, kind: repo.kind }));
      }
      const ready = await request<Repo>(`/repos/${repo.id}`);
      const files = await request<RepoFile[]>(`/repos/${repo.id}/files`);
      setRepos((all) => [...all.filter((other) => other.id !== ready.id), ready]);
      setOpen({ repo: ready, files });
      setTarget(null);
      setInput("");
    } catch (problem) {
      setError((problem as Error).message);
    } finally {
      setProgress(null);
    }
  }

  async function add() {
    setError(null);
    const source = repoSource(input);
    setProgress({ name: input.trim(), job: null, kind: "github_url" in source ? "github" : "folder" });
    try {
      await show(await request<Repo>("/repos", source));
    } catch (problem) {
      setError((problem as Error).message);
      setProgress(null);
    }
  }

  function openFile(path: string, start?: number, end?: number) {
    setTarget((last) => ({ path, start, end, key: (last?.key ?? 0) + 1 }));
    setPane("code");
  }

  const cite = (source: Source) => openFile(source.source, source.start_line, source.end_line);
  const job = progress?.job;

  const status = progress ? (
    <div role="status" className="space-y-1.5">
      <p className="truncate text-sm">
        {job?.stage || `Preparing ${progress.name}`}
        {job?.total ? ` (${job.done} of ${job.total})` : "…"}
      </p>
      <progress className="progress" max={job?.total || undefined} value={job?.total ? job.done : undefined} />
    </div>
  ) : error ? (
    <p role="alert" className="text-sm text-destructive">
      {error}
    </p>
  ) : null;

  if (!open) {
    return (
      <StartPage
        repos={repos}
        input={input}
        onInput={setInput}
        onSubmit={() => void add()}
        onOpenRepo={(repo) => void show(repo)}
        progress={progress}
        error={error}
      />
    );
  }

  const panes: [Pane, string][] = [
    ["files", "Files"],
    ["code", "Code"],
    ["chat", "Chat"],
  ];

  return (
    <main className="flex h-dvh flex-col">
      <header className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-2.5">
        <h1 className="min-w-0 truncate text-base font-semibold" title={open.repo.location}>
          {open.repo.name}
        </h1>
        <p className="text-sm text-muted-foreground">{open.files.length} files</p>
        <div className="ml-auto flex items-center gap-2">
          <Account />
          <Button variant="ghost" disabled={Boolean(progress)} onClick={() => void show(open.repo, true)}>
            Reindex
          </Button>
          <Button variant="outline" onClick={() => { setOpen(null); setError(null); setPane("chat"); }}>
            Change repository
          </Button>
        </div>
        {status ? <div className="w-full">{status}</div> : null}
      </header>

      <div className="flex gap-1 px-3 pb-2 lg:hidden">
        {panes.map(([id, label]) => (
          <Button key={id} variant={pane === id ? "secondary" : "ghost"} aria-pressed={pane === id} onClick={() => setPane(id)}>
            {label}
          </Button>
        ))}
      </div>

      <div className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[15rem_minmax(0,1fr)_minmax(22rem,30rem)]">
        {/* Panes stay mounted when hidden, so the conversation survives switching on a narrow screen. */}
        <div className={`min-h-0 bg-panel ${pane === "files" ? "" : "hidden"} lg:block`}>
          <FileTree paths={open.files.map((file) => file.path)} current={target?.path ?? null} onOpen={openFile} />
        </div>
        <div className={`min-h-0 min-w-0 bg-code ${pane === "code" ? "" : "hidden"} lg:block`}>
          <CodeViewer repoId={open.repo.id} target={target} />
        </div>
        <div className={`min-h-0 min-w-0 bg-panel ${pane === "chat" ? "" : "hidden"} lg:block`}>
          <Chat key={open.repo.id} repoId={open.repo.id} onCite={cite} />
        </div>
      </div>
    </main>
  );
}
