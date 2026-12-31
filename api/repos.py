# api/repos.py

import json
import logging
import os
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from api.jobs import Job, JobRunner, QueueJobRunner
from embeddings.embedder import get_embedding_model
from loaders.github import RepoRef, clone_or_update, parse_github_url
from rag_pipeline.pipeline import RAGPipeline, RAGSettings
from vectorstore.vector_store import IndexStats, collection_name_for

logger = logging.getLogger(__name__)


@dataclass
class Repo:
    # The id is the Chroma collection name the CLI and the Streamlit app use for the same codebase,
    # so all three share one index.
    id: str
    name: str
    kind: str  # "folder" or "github"
    location: str  # the folder path or the GitHub URL
    folder: Path | None = None  # known up front for folders, after the first clone for GitHub repos
    github: RepoRef | None = None
    status: str = "not_indexed"  # not_indexed, indexing, ready or failed
    stats: IndexStats | None = None
    job: Job | None = None
    pipeline: RAGPipeline | None = None  # the last index that finished; answers keep using it during a rebuild
    private: bool = False  # a private GitHub repo: only its owner sees it here
    owner: str | None = None  # the GitHub login that added a private repo

    def visible_to(self, login: str | None) -> bool:
        return not self.private or (login is not None and login == self.owner)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "location": self.location,
            "status": self.status,
            "stats": asdict(self.stats) if self.stats else None,
            "job_id": self.job.id if self.job else None,
            "private": self.private,
        }

    def to_record(self) -> dict:
        """What is needed to list the repo again after a restart; tokens are never part of a Repo."""
        return {
            "kind": self.kind,
            "location": self.location,
            "owner": self.owner,
            "folder": str(self.folder) if self.folder else None,
            "stats": asdict(self.stats) if self.stats else None,
        }


def build_index(
    spec: dict,
    settings: RAGSettings,
    embedding=None,
    repo_cache: str | Path = ".repos",
    report: Callable[[str, int, int], None] | None = None,
) -> tuple[RAGPipeline, IndexStats]:
    """Clones (for GitHub repos) and indexes the codebase a job spec describes; used by both job runners."""
    report = report or (lambda stage, done, total: None)
    settings = replace(settings, **spec.get("settings", {}))
    if spec["github"]:
        ref = RepoRef(**spec["github"])
        report(f"Cloning {spec['name']}", 0, 0)
        folder = clone_or_update(ref, repo_cache, token=spec.get("token"))
    else:
        folder = Path(spec["folder"])
    embedding = embedding or get_embedding_model(settings.embedding_model)
    rag = RAGPipeline(folder, settings, collection_name=spec["repo_id"], embedding=embedding)
    return rag, rag.build_knowledge_base(progress=report)


class RepoRegistry:
    """
    The codebases this API knows about, and the index jobs that build them.

    With a `saved` file the list survives a restart; without one it lives in memory only.
    """

    def __init__(
        self,
        settings: RAGSettings,
        jobs: JobRunner | QueueJobRunner,
        embedding=None,
        repo_cache: str | Path = ".repos",
        saved: str | Path | None = None,
    ):
        self.settings = settings
        self.jobs = jobs
        self.embedding = embedding
        self.repo_cache = Path(repo_cache)
        self._repos: dict[str, Repo] = {}
        self._lock = threading.Lock()
        self.saved = None  # set after loading, so restoring the list does not write it back
        if saved:
            self._load(Path(saved))
            self.saved = Path(saved)

    def add_folder(self, path: str) -> tuple[Repo, bool]:
        folder = Path(path).expanduser().resolve()
        allowed_root = os.getenv("RAG_ALLOWED_ROOT")
        if allowed_root and not folder.is_relative_to(Path(allowed_root).resolve()):
            raise ValueError(f"Only folders inside {allowed_root} can be indexed on this server.")
        if not folder.is_dir():
            raise ValueError(f"Folder not found: {path}")
        return self._add(Repo(collection_name_for(str(folder)), folder.name, "folder", str(folder), folder=folder))

    def add_github(self, url: str, owner: str | None = None) -> tuple[Repo, bool]:
        """A public repo is shared by everyone; a private one (owner given) gets its own index per user."""
        ref = parse_github_url(url)
        if owner is None:
            return self._add(Repo(collection_name_for(f"github:{ref.name}"), ref.name, "github", url, github=ref))
        repo_id = collection_name_for(f"github:{owner}:{ref.name}")
        return self._add(Repo(repo_id, ref.name, "github", url, github=ref, private=True, owner=owner))

    def get(self, repo_id: str) -> Repo | None:
        repo = self._repos.get(repo_id)
        if repo and self.jobs.remote:
            self._follow(repo)
        return repo

    def all(self) -> list[Repo]:
        return [self.get(repo_id) for repo_id in list(self._repos)]

    def open_index(self, repo: Repo) -> RAGPipeline | None:
        """The repo's index; one built before a restart is opened on first use, None means there is none yet."""
        with self._lock:
            if repo.pipeline is None and repo.stats is not None and repo.folder is not None:
                rag = self._open(repo)
                if rag.store.count():
                    repo.pipeline = rag
                else:  # the index was deleted, or built with another embedding model
                    repo.stats = None
                    repo.status = "not_indexed" if repo.status == "ready" else repo.status
                    self._save()
            return repo.pipeline

    def index(self, repo: Repo, token: str | None = None) -> Job:
        """Starts an index job for the repo, or returns the one already running; private repos need a token."""
        with self._lock:
            if repo.job and repo.job.active:
                return repo.job
            repo.status = "indexing"
            if self.jobs.remote:
                repo.job = self.jobs.submit(repo.id, self.job_spec(repo, token))
            else:
                repo.job = self.jobs.submit(repo.id, lambda job: self._build(repo, job, token))
            return repo.job

    def job_spec(self, repo: Repo, token: str | None = None) -> dict:
        """
        Everything the worker process needs to index the repo; it must survive a trip through JSON.

        A private repo's token rides along so the worker can clone it. Job records never copy the spec,
        so the token does not reach GET /jobs or the job store.
        """
        keys = ("embedding_model", "chunk_size", "chunk_overlap")
        spec = {
            "repo_id": repo.id,
            "name": repo.name,
            "kind": repo.kind,
            "folder": str(repo.folder) if repo.folder else None,
            "github": asdict(repo.github) if repo.github else None,
            "settings": {key: getattr(self.settings, key) for key in keys},
        }
        return spec | ({"token": token} if token else {})

    def _follow(self, repo: Repo) -> None:
        """Picks up the worker's progress, and opens the shared index once its job is done."""
        with self._lock:
            if repo.job is None or repo.status != "indexing":
                return
            repo.job = self.jobs.get(repo.job.id) or repo.job
            if repo.job.status == "failed":
                repo.status = "failed"
            elif repo.job.status == "done":
                repo.folder = Path(repo.job.folder) if repo.job.folder else repo.folder
                repo.pipeline = self._open(repo)
                repo.stats, repo.status = IndexStats(**repo.job.stats), "ready"
                self._save()

    def _open(self, repo: Repo) -> RAGPipeline:
        embedding = self.embedding or get_embedding_model(self.settings.embedding_model)
        return RAGPipeline(repo.folder, self.settings, collection_name=repo.id, embedding=embedding)

    def _save(self) -> None:
        # Called with the lock held. The list is a convenience, so a full or read-only disk only logs a warning.
        if self.saved is None:
            return
        partial = self.saved.with_suffix(".tmp")
        try:
            self.saved.parent.mkdir(parents=True, exist_ok=True)
            records = [repo.to_record() for repo in self._repos.values()]
            partial.write_text(json.dumps({"repos": records}, indent=2), encoding="utf-8")
            partial.replace(self.saved)  # in one step, so a crash cannot leave half a file
        except OSError as exc:
            logger.warning("Could not save the repository list to %s: %s", self.saved, exc)

    def _load(self, saved: Path) -> None:
        """Lists the saved repos again; ones that can no longer be opened are left out."""
        if not saved.is_file():
            return
        try:
            records = list(json.loads(saved.read_text(encoding="utf-8"))["repos"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ignoring the repository list in %s: %s", saved, exc)
            return
        for record in records:
            try:
                self._restore(record)
            except (ValueError, KeyError, TypeError) as exc:
                logger.warning("Not restoring a saved repository: %s", exc)

    def _restore(self, record: dict) -> None:
        # Through add_folder and add_github, so the allowed root and the URL checks apply again.
        if record["kind"] == "folder":
            repo, _ = self.add_folder(record["location"])
        else:
            repo, _ = self.add_github(record["location"], owner=record["owner"])
            repo.folder = Path(record["folder"]) if record["folder"] else None
        if record["stats"] and repo.folder and repo.folder.is_dir():
            repo.stats, repo.status = IndexStats(**record["stats"]), "ready"

    def _add(self, repo: Repo) -> tuple[Repo, bool]:
        with self._lock:
            if repo.id in self._repos:
                return self._repos[repo.id], False
            self._repos[repo.id] = repo
            self._save()
            return repo, True

    def _build(self, repo: Repo, job: Job, token: str | None = None) -> dict:
        # Runs on a worker thread.
        try:
            spec = self.job_spec(repo, token)
            rag, stats = build_index(spec, self.settings, self.embedding, self.repo_cache, job.report)
        except Exception:
            repo.status = "failed"
            raise
        repo.folder, job.folder = rag.codebase_path, str(rag.codebase_path)
        with self._lock:
            repo.pipeline, repo.stats, repo.status = rag, stats, "ready"
            self._save()
        return asdict(stats)
