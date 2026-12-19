// web/src/components/workspace.tsx
"use client";

import { useEffect, useState } from "react";
import { Account } from "@/components/account";
import { Chat } from "@/components/chat";
import { CodeViewer, type Target } from "@/components/code-viewer";
import { FileTree } from "@/components/file-tree";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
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
  const [progress, setProgress] = useState<{ name: string; job: Job | null } | null>(null);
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
    setProgress({ name: repo.name, job: null });
    try {
      if (reindex || repo.status !== "ready") {
        const job = await request<Job>(`/repos/${repo.id}/index`, undefined, "POST");
        await waitForJob(job, (latest) => setProgress({ name: repo.name, job: latest }));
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
    setProgress({ name: input.trim(), job: null });
    try {
      await show(await request<Repo>("/repos", repoSource(input)));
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

  const picker = (
    <form
      className="flex w-full gap-2"
      onSubmit={(event) => {
        event.preventDefault();
        if (input.trim() && !progress) void add();
      }}
    >
      <Input
        aria-label="Folder path or GitHub URL"
        placeholder="Folder path or GitHub URL"
        className="bg-background"
        value={input}
        onChange={(event) => setInput(event.target.value)}
      />
      <Button type="submit" disabled={!input.trim() || Boolean(progress)}>
        Open repository
      </Button>
    </form>
  );

  if (!open) {
    return (
      <main className="mx-auto flex min-h-dvh w-full max-w-xl flex-col justify-center gap-6 px-6 py-12">
        <div className="fixed top-3 right-4">
          <Account />
        </div>
        <div className="space-y-3">
          <h1 className="text-4xl font-semibold tracking-tight text-balance">Ask your codebase</h1>
          <p className="text-muted-foreground">
            Open a folder on this machine or a GitHub repository (private ones after you sign in). Every answer points to
            the exact lines it came from.
          </p>
        </div>
        {picker}
        {status}
        {repos.length ? (
          <section className="space-y-2">
            <h2 className="text-sm font-semibold">Already added</h2>
            <ul>
              {repos.map((repo) => (
                <li key={repo.id}>
                  <button type="button" className="source-row py-2" disabled={Boolean(progress)} onClick={() => void show(repo)}>
                    <span className="shrink-0 font-medium">{repo.name}</span>
                    {repo.private ? <span className="shrink-0 text-xs text-muted-foreground">private</span> : null}
                    <span className="truncate text-muted-foreground">{repo.location}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        ) : null}
      </main>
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
