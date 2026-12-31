# api/app.py
#
# One HTTP service for every client: register a codebase, index it in the background, then search
# it or ask questions with the answer streamed as server-sent events. Run it with `python -m api`.

import json
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Body, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from fastapi.sse import EventSourceResponse, format_sse_event

from api.github_auth import GitHubApp, GitHubClient, GitHubError
from api.jobs import Job, JobRunner, QueueJobRunner, RedisJobStore
from api.repos import Repo, RepoRegistry
from api.schemas import ChatIn, RepoIn, SearchIn, ThreadIn, WikiIn
from api.sessions import COOKIE, SESSION_SECONDS, Session, SessionStore
from api.threads import MemoryThreads, PostgresThreads, open_threads
from embeddings.embedder import get_embedding_model
from loaders.code_loader import read_text
from loaders.github import parse_github_url
from rag_pipeline import tracing
from rag_pipeline.agent import SEARCH_K, ToolError, agent_events, run_tool
from rag_pipeline.generator import LLM, available_providers, get_llm
from rag_pipeline.pipeline import PROJECT_ROOT, RAGPipeline, RAGSettings, Sources, Step, Token, answer_text
from rag_pipeline.wiki import build_wiki, github_base, wiki_dir
from utils.chunker import chunk_body
from vectorstore.vector_store import StoredChunk

REPO_CACHE = Path(os.getenv("RAG_REPO_CACHE", str(PROJECT_ROOT / ".repos")))
WARM_UP = os.getenv("RAG_WARM_UP", "1") != "0"
LOCAL_USER = "local"  # who owns threads when sign-in is not configured (a single-user setup)


def default_github() -> GitHubClient | None:
    app = GitHubApp.from_env()
    return GitHubClient(app) if app else None


def safe_next(path: str | None) -> str:
    """Only a path on this site, so the sign-in link cannot send people elsewhere afterwards."""
    if not path or not path.startswith("/") or path.startswith("//") or "\\" in path:
        return "/"
    return path


def default_llm(provider: str | None, model: str | None) -> LLM | None:
    """The named provider, else the first one configured on this machine, else none (retrieval only)."""
    provider = provider or next(iter(available_providers()), "none")
    return None if provider == "none" else get_llm(provider, model)


def warm_models(settings: RAGSettings, embedding=None) -> None:
    """Loads the embedding model and a local Ollama model before the first request needs them."""
    with suppress(Exception):
        (embedding or get_embedding_model(settings.embedding_model)).embed_query("warm up")
    with suppress(Exception):
        if next(iter(available_providers()), None) == "ollama":
            get_llm("ollama").warm_up()


def source_dict(n: int, chunk: StoredChunk) -> dict:
    meta = chunk.metadata
    return {
        "n": n,
        "source": meta["source"],
        "start_line": meta["start_line"],
        "end_line": meta["end_line"],
        "symbol": meta.get("symbol", ""),
        "language": meta.get("language", "text"),
        "code": chunk_body(chunk.text, meta.get("header_lines", 0)),
    }


def sse_message(event: str, data: dict) -> bytes:
    return format_sse_event(event=event, data_str=json.dumps(data))


def sse_answer(
    events: Iterator[Step | Sources | Token],
    llm: LLM | None,
    on_done: Callable[[str, list[dict]], None] | None = None,
) -> Iterator[bytes]:
    """
    Encodes answer events as server-sent events; the stream always ends with done or error.

    on_done gets the finished answer and its sources (to save it in a thread) before done is sent.
    """
    search_query, answer, sources = "", [], []
    try:
        for event in events:
            if isinstance(event, Step):
                yield sse_message("step", {"label": event.label})
            elif isinstance(event, Sources):
                search_query = event.search_query
                sources = [source_dict(n, chunk) for n, chunk in enumerate(event.chunks, 1)]
                yield sse_message("sources", {"search_query": search_query, "sources": sources})
            else:
                answer.append(event.text)
                yield sse_message("token", {"text": event.text})
        if on_done:
            on_done("".join(answer), sources)
    except Exception as exc:  # the 200 status is already sent, so a failure travels as an event
        yield sse_message("error", {"message": str(exc)})
        return
    done = {"answer": "".join(answer), "search_query": search_query}
    done |= {"provider": llm.provider, "model": llm.model} if llm else {"provider": "none", "model": None}
    yield sse_message("done", done)


def tool_result(rag: RAGPipeline, name: str, arguments: dict, k: int) -> dict:
    try:
        label, result = run_tool(rag, name, arguments, k)
    except ToolError as exc:  # a bad call is the caller's mistake, not a server failure
        raise HTTPException(400, str(exc)) from exc
    return {"label": label, "result": result}


def indexed_languages(rag: RAGPipeline) -> dict[str, str]:
    """Every file the index holds, with its language: the only files a client may browse."""
    return {c.metadata["source"]: c.metadata.get("language", "text") for c in rag.store.all_chunks()}


def job_runner(settings: RAGSettings, max_workers: int) -> JobRunner | QueueJobRunner:
    """The separate worker process when REDIS_URL is set, else threads inside this process."""
    redis_url = os.getenv("REDIS_URL")
    if not redis_url:
        return JobRunner(max_workers)
    import redis

    from api.worker import ArqQueue, require_shared_store

    require_shared_store(settings)
    return QueueJobRunner(RedisJobStore(redis.Redis.from_url(redis_url)), ArqQueue(redis_url))


def create_app(  # noqa: PLR0913, PLR0915, PLR0917 (one function registers every route; tests swap each part)
    settings: RAGSettings | None = None,
    embedding=None,
    llm_factory: Callable[[str | None, str | None], LLM | None] = default_llm,
    repo_cache: str | Path = REPO_CACHE,
    max_workers: int = 2,
    warm_up: bool = WARM_UP,
    jobs: JobRunner | QueueJobRunner | None = None,
    github: GitHubClient | Literal["env"] | None = "env",
    threads: MemoryThreads | PostgresThreads | None = None,
) -> FastAPI:
    settings = settings or RAGSettings()
    jobs = jobs or job_runner(settings, max_workers)
    repos = RepoRegistry(settings, jobs, embedding, repo_cache, saved=Path(repo_cache) / "repos.json")
    github = default_github() if github == "env" else github
    sessions = SessionStore()
    threads = threads or open_threads(settings)
    wiki_jobs = JobRunner(1)  # wikis are written by this process: the model that summarises runs here

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if warm_up:
            app.state.warm_thread = threading.Thread(
                target=warm_models, args=(repos.settings, embedding), name="warm-up", daemon=True
            )
            app.state.warm_thread.start()
        yield
        jobs.shutdown()
        wiki_jobs.shutdown()
        tracing.flush()

    app = FastAPI(title="Codebase RAG Assistant", version="0.2.0", lifespan=lifespan)

    def current_session(request: Request) -> Session | None:
        return sessions.get(request.cookies.get(COOKIE))

    def login_of(session: Session | None) -> str | None:
        return session.user.login if session else None

    def thread_user(session: Session | None) -> str:
        """Threads belong to the signed-in user; with sign-in off, a local setup has one user."""
        if github is None:
            return LOCAL_USER
        if session is None:
            raise HTTPException(401, "Sign in with GitHub to save threads")
        return session.user.login

    # A private repo answers 404 to everyone but its owner, so its existence is not given away.
    def find_repo(repo_id: str, session: Annotated[Session | None, Depends(current_session)] = None) -> Repo:
        repo = repos.get(repo_id)
        if repo is None or not repo.visible_to(login_of(session)):
            raise HTTPException(404, f"No repository with id {repo_id}")
        return repo

    def ready_index(repo_id: str, session: Annotated[Session | None, Depends(current_session)] = None) -> RAGPipeline:
        repo = find_repo(repo_id, session)
        rag = repos.open_index(repo)
        if rag is None:
            busy = repo.status == "indexing"
            raise HTTPException(409, "The first index is still building" if busy else "Index this repository first")
        return rag

    session_dep = Annotated[Session | None, Depends(current_session)]
    repo_dep = Annotated[Repo, Depends(find_repo)]
    index_dep = Annotated[RAGPipeline, Depends(ready_index)]

    @app.get("/health")
    def health() -> dict:
        # folder: the only place folders can be indexed from, so a client can offer it; None means anywhere
        return {"status": "ok", "repos": len(repos.all()), "folder": os.getenv("RAG_ALLOWED_ROOT") or None}

    @app.get("/auth/me")
    def me(session: session_dep) -> dict:
        user = session.user if session else None
        return {"configured": github is not None, "user": asdict(user) if user else None}

    @app.get("/auth/github/login")
    def login(next: str = "/") -> RedirectResponse:
        if github is None:
            raise HTTPException(404, "GitHub sign-in is not configured: set GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET")
        return RedirectResponse(github.authorize_url(sessions.new_state(safe_next(next))), status_code=307)

    @app.get("/auth/github/callback")
    def callback(code: str, state: str) -> RedirectResponse:
        if github is None:
            raise HTTPException(404, "GitHub sign-in is not configured")
        next_path = sessions.take_state(state)
        if next_path is None:
            raise HTTPException(400, "This sign-in link has expired or was not started here; sign in again")
        try:
            token = github.exchange(code)
            user = github.user(token)
        except GitHubError as exc:
            raise HTTPException(400, str(exc)) from exc
        session = sessions.create(user, token)
        response = RedirectResponse(next_path, status_code=303)
        response.set_cookie(
            COOKIE,
            session.id,
            max_age=SESSION_SECONDS,
            httponly=True,
            samesite="lax",
            secure=github.app.secure_cookies,
            path="/",
        )
        return response

    @app.post("/auth/logout", status_code=204)
    def logout(request: Request) -> Response:
        sessions.delete(request.cookies.get(COOKIE))
        response = Response(status_code=204)
        response.delete_cookie(COOKIE, path="/")
        return response

    @app.post("/repos", status_code=201)
    def add_repo(body: RepoIn, response: Response, session: session_dep) -> dict:
        try:
            if body.path is not None:
                repo, created = repos.add_folder(body.path)
            else:
                repo, created = repos.add_github(body.github_url, owner=private_owner(body.github_url, session))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not created:
            response.status_code = 200
        return repo.to_dict()

    def private_owner(url: str, session: Session | None) -> str | None:
        """Signed in, ask GitHub whether the repo is private: then it is indexed for this user alone."""
        if session is None or github is None:
            return None
        ref = parse_github_url(url)
        try:
            private = github.repo_is_private(session.token, ref.owner, ref.repo)
        except GitHubError as exc:
            raise HTTPException(502, str(exc)) from exc
        if private is None:
            raise ValueError(f"GitHub says {ref.owner}/{ref.repo} does not exist or {session.user.login} cannot see it")
        return session.user.login if private else None

    @app.get("/repos")
    def list_repos(session: session_dep) -> list[dict]:
        return [repo.to_dict() for repo in repos.all() if repo.visible_to(login_of(session))]

    @app.get("/repos/{repo_id}")
    def get_repo(repo: repo_dep) -> dict:
        return repo.to_dict()

    @app.post("/repos/{repo_id}/index", status_code=202)
    def index_repo(repo: repo_dep, session: session_dep) -> dict:
        # Only the owner can see a private repo here, so the session's token is the owner's own.
        return repos.index(repo, session.token if repo.private and session else None).to_dict()

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = jobs.get(job_id) or wiki_jobs.get(job_id)
        if job is None:
            raise HTTPException(404, f"No job with id {job_id}")
        return job.to_dict()

    @app.post("/repos/{repo_id}/search")
    def search(rag: index_dep, body: SearchIn) -> list[dict]:
        chunks = rag.retrieve(body.query, body.k)
        return [source_dict(n, chunk) for n, chunk in enumerate(chunks, 1)]

    @app.get("/repos/{repo_id}/files")
    def files(rag: index_dep) -> list[dict]:
        languages = indexed_languages(rag)
        return [{"path": path, "language": languages[path]} for path in sorted(languages)]

    @app.get("/repos/{repo_id}/file")
    def read_file(repo_id: str, path: str, session: session_dep) -> dict:
        """One indexed file in full, so a client can show the lines an answer cites."""
        rag = ready_index(repo_id, session)  # after `path` is validated, so a missing path is a 422
        language = indexed_languages(rag).get(path)
        file = rag.codebase_path / path
        text = read_text(file) if language is not None and file.is_file() else None
        if text is None:
            raise HTTPException(404, f"{path} is not a file in the index")
        return {"path": path, "language": language, "content": text.replace("\r\n", "\n")}

    @app.get("/repos/{repo_id}/symbols")
    def symbols(repo_id: str, name: str, session: session_dep) -> list[dict]:
        """Where a function, class or method is defined; `name` may be qualified (Class.method) or plain."""
        hits = ready_index(repo_id, session).ensure_graph().find_symbols(name)
        return [
            {"path": h.path, "name": h.name, "kind": h.kind, "start_line": h.start, "end_line": h.end} for h in hits
        ]

    @app.get("/repos/{repo_id}/symbols/{name}/callers")
    def callers(rag: index_dep, name: str) -> list[dict]:
        """Every call of a name in the repo, with the file, line and the definition the call sits in."""
        return [asdict(hit) for hit in rag.ensure_graph().callers(name)]

    @app.post("/repos/{repo_id}/wiki", status_code=202)
    def start_wiki(repo: repo_dep, rag: index_dep, body: WikiIn) -> dict:
        """Writes the repo's wiki in the background: one Markdown page per module with a diagram and summary."""
        try:
            llm = llm_factory(body.provider, body.model)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        source_base = github_base(repo.github) if repo.github else None

        def write_wiki(job: Job) -> dict:
            result = build_wiki(
                rag.ensure_graph(), rag.codebase_path, wiki_dir(repo.id, repo_cache), llm, source_base, job.report
            )
            return {"pages": len(result.pages), "failed": result.failed}

        return wiki_jobs.submit(repo.id, write_wiki).to_dict()

    @app.get("/repos/{repo_id}/wiki")
    def list_wiki(repo: repo_dep) -> dict:
        repo_id = repo.id
        folder = wiki_dir(repo_id, repo_cache)
        if not (folder / "index.md").is_file():
            raise HTTPException(404, "No wiki yet: POST /repos/{id}/wiki writes one")
        pages = ["index.md", *sorted(p.relative_to(folder).as_posix() for p in (folder / "modules").rglob("*.md"))]
        return {"folder": str(folder), "pages": pages}

    @app.get("/repos/{repo_id}/wiki/{page:path}")
    def read_wiki_page(repo: repo_dep, page: str) -> Response:
        folder = wiki_dir(repo.id, repo_cache).resolve()
        target = (folder / page).resolve()
        if not target.is_relative_to(folder) or target.suffix != ".md":
            raise HTTPException(400, "Only wiki pages can be read here")
        if not target.is_file():
            raise HTTPException(404, f"No wiki page {page}")
        return Response(target.read_text(encoding="utf-8"), media_type="text/markdown; charset=utf-8")

    @app.post("/repos/{repo_id}/tools/{name}")
    def tool(rag: index_dep, name: str, arguments: Annotated[dict | None, Body()] = None, k: int = SEARCH_K) -> dict:
        """Runs one of the agent's tools (search_code, read_file, list_dir, grep, find_references, who_calls)."""
        return tool_result(rag, name, arguments or {}, k)

    @app.post("/repos/{repo_id}/chat", responses={200: {"content": {"text/event-stream": {}}}})
    def chat(repo: repo_dep, rag: index_dep, body: ChatIn, session: session_dep) -> EventSourceResponse:
        """
        Streams step, sources and token events, then done (or error).

        With a thread_id the question and answer are saved in that thread, and the thread's messages are
        the history when the request sends none.
        """
        thread = find_thread(body.thread_id, session, repo.id) if body.thread_id else None
        try:
            llm = llm_factory(body.provider, body.model)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        history = [message.model_dump() for message in body.history]
        if thread and not history:
            history = [{"role": m.role, "content": m.content} for m in thread.messages]
        on_done = None
        if thread:

            def on_done(answer: str, sources: list[dict]) -> None:
                threads.append(thread.id, "user", body.question, [])
                threads.append(thread.id, "assistant", answer, sources)

        if body.mode == "agent" and llm is not None:
            events = agent_events(rag, body.question, llm, history, body.k, body.rerank)
        else:
            events = rag.answer_events(body.question, llm, history, body.rewrite_followups, body.k, body.rerank)
        # A thread's answers share a Langfuse session, so a whole conversation can be read together.
        events = tracing.stream(
            "chat", events, answer_text, kind="chain", input=body.question, session_id=body.thread_id
        )
        return EventSourceResponse(sse_answer(events, llm, on_done))

    def find_thread(thread_id: str, session: Session | None, repo_id: str | None = None):
        thread = threads.get(thread_id, thread_user(session))
        if thread is None or (repo_id is not None and thread.repo != repo_id):
            raise HTTPException(404, f"No thread with id {thread_id}")
        return thread

    @app.get("/repos/{repo_id}/threads")
    def list_threads(repo: repo_dep, session: session_dep) -> list[dict]:
        """The signed-in user's saved threads for this repo, newest first."""
        return [thread.summary() for thread in threads.in_repo(repo.id, thread_user(session))]

    @app.post("/repos/{repo_id}/threads", status_code=201)
    def create_thread(repo: repo_dep, session: session_dep, body: ThreadIn | None = None) -> dict:
        return threads.create(repo.id, thread_user(session), body.title if body else "").to_dict()

    @app.get("/threads/{thread_id}")
    def get_thread(thread_id: str, session: session_dep) -> dict:
        return find_thread(thread_id, session).to_dict()

    @app.delete("/threads/{thread_id}", status_code=204)
    def delete_thread(thread_id: str, session: session_dep) -> Response:
        if not threads.delete(thread_id, thread_user(session)):
            raise HTTPException(404, f"No thread with id {thread_id}")
        return Response(status_code=204)

    return app
