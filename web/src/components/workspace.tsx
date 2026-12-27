// web/src/components/workspace.tsx
"use client";

import { RefreshCw, Search } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Account } from "@/components/account";
import { Brand } from "@/components/brand";
import { Chat, type ChatHandle } from "@/components/chat";
import { CodeViewer, type Target } from "@/components/code-viewer";
import { FileTree } from "@/components/file-tree";
import { QuickOpen } from "@/components/quick-open";
import { StartPage, repoSize, type Progress } from "@/components/start-page";
import { Button } from "@/components/ui/button";
import { Segmented } from "@/components/ui/segmented";
import { statusLabel } from "@/components/ui/status-dot";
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
  const [folder, setFolder] = useState<string | null>(null);
  const [open, setOpen] = useState<{ repo: Repo; files: RepoFile[] } | null>(null);
  const [input, setInput] = useState("");
  const [progress, setProgress] = useState<Progress | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [target, setTarget] = useState<Target | null>(null);
  const [pane, setPane] = useState<Pane>("chat");
  const [finding, setFinding] = useState(false);
  const chat = useRef<ChatHandle>(null);
  const repoOpen = open !== null;

  useEffect(() => {
    request<Repo[]>("/repos", undefined, "GET")
      .then(setRepos)
      .catch((problem: Error) => setError(problem.message));
    request<{ folder?: string | null }>("/health")
      .then((health) => setFolder(health.folder ?? null))
      .catch(() => {}); // only the example button depends on it
  }, []);

  // Ctrl K (Cmd K on a Mac) opens quick-open while a repository is open.
  useEffect(() => {
    if (!repoOpen) return;
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setFinding(true);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [repoOpen]);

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

  async function add(typed: string) {
    setError(null);
    const source = repoSource(typed);
    setProgress({ name: typed.trim(), job: null, kind: "github_url" in source ? "github" : "folder" });
    try {
      await show(await request<Repo>("/repos", source));
    } catch (problem) {
      setError((problem as Error).message);
      setProgress(null);
    }
  }

  function openFile(path: string, start?: number, end?: number, cite?: number) {
    setTarget((last) => ({ path, start, end, cite, key: (last?.key ?? 0) + 1 }));
    setPane("code");
  }

  const cite = (source: Source) => openFile(source.source, source.start_line, source.end_line, source.n);
  const job = progress?.job;

  // While a reindex runs (or after it failed), a slim strip under the top bar says so.
  const status = progress ? (
    <div role="status" className="flex items-center gap-3 border-b bg-panel px-4 py-1.5 text-xs text-muted-foreground">
      <span className="shrink-0">
        {job?.stage || `Preparing ${progress.name}`}
        {job?.total ? ` · ${job.done} of ${job.total}` : "…"}
      </span>
      <progress className="progress" max={job?.total || undefined} value={job?.total ? job.done : undefined} />
    </div>
  ) : error ? (
    <p role="alert" className="border-b bg-destructive/10 px-4 py-1.5 text-xs text-destructive">
      {error}
    </p>
  ) : null;

  if (!open) {
    return (
      <StartPage
        repos={repos}
        folder={folder}
        input={input}
        onInput={setInput}
        onSubmit={() => void add(input)}
        onTry={(value) => {
          setInput(value);
          void add(value);
        }}
        onOpenRepo={(repo) => void show(repo)}
        progress={progress}
        error={error}
      />
    );
  }

  const size = repoSize(open.repo);
  const home = () => {
    setOpen(null);
    setError(null);
    setPane("chat");
  };

  return (
    <main className="flex h-dvh flex-col">
      <header className="flex h-12 shrink-0 items-center gap-3 border-b bg-panel px-3 sm:px-4">
        <Brand onHome={home} />
        <span aria-hidden className="hidden text-faint sm:inline">
          /
        </span>
        <h1 className="min-w-0 truncate font-medium" title={open.repo.location}>
          {open.repo.name}
        </h1>
        <span className="hidden shrink-0 items-center gap-2 rounded-full border px-2.5 py-0.5 text-xs text-muted-foreground md:inline-flex">
          <span aria-hidden data-status={open.repo.status} className="status-dot" />
          {statusLabel(open.repo.status)}
          {size ? ` · ${size}` : ""}
        </span>
        <button
          type="button"
          aria-label="Search files or ask a question (Ctrl K)"
          onClick={() => setFinding(true)}
          className="ml-auto flex shrink-0 items-center gap-2 rounded-lg border bg-panel-2 px-2.5 py-1.5 text-[0.8125rem] text-faint hover:border-input hover:text-muted-foreground focus-visible:outline-2 md:w-72"
        >
          <Search aria-hidden className="size-3.5" />
          <span className="hidden md:inline">Search files or ask a question</span>
          <kbd className="kbd ml-auto hidden md:inline-block">Ctrl K</kbd>
        </button>
        <div className="flex shrink-0 items-center gap-1.5">
          <Account />
          <Button variant="ghost" size="sm" disabled={Boolean(progress)} onClick={() => void show(open.repo, true)}>
            <RefreshCw aria-hidden />
            <span className="hidden sm:inline">Reindex</span>
          </Button>
        </div>
      </header>
      {status}

      <div className="flex justify-center border-b px-3 py-2 lg:hidden">
        <Segmented
          label="Pane"
          value={pane}
          onChange={setPane}
          options={[
            { value: "files", label: "Files" },
            { value: "code", label: "Code" },
            { value: "chat", label: "Chat" },
          ]}
        />
      </div>

      <div className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[15rem_minmax(0,1fr)_minmax(22rem,28rem)]">
        {/* Panes stay mounted when hidden, so the conversation survives switching on a narrow screen. */}
        <div className={`min-h-0 border-r bg-panel ${pane === "files" ? "" : "hidden"} lg:block`}>
          <FileTree paths={open.files.map((file) => file.path)} current={target?.path ?? null} onOpen={openFile} />
        </div>
        <div className={`min-h-0 min-w-0 bg-code ${pane === "code" ? "" : "hidden"} lg:block`}>
          <CodeViewer repoId={open.repo.id} target={target} />
        </div>
        <div className={`min-h-0 min-w-0 border-l bg-panel ${pane === "chat" ? "" : "hidden"} lg:block`}>
          <Chat key={open.repo.id} ref={chat} repoId={open.repo.id} onCite={cite} />
        </div>
      </div>

      <QuickOpen
        open={finding}
        paths={open.files.map((file) => file.path)}
        onClose={() => setFinding(false)}
        onOpenFile={(path) => openFile(path)}
        onAsk={(question) => {
          setPane("chat");
          chat.current?.ask(question);
        }}
      />
    </main>
  );
}
