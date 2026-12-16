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
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException, Response
from fastapi.sse import EventSourceResponse, format_sse_event

from api.jobs import Job, JobRunner, QueueJobRunner, RedisJobStore
from api.repos import Repo, RepoRegistry
from api.schemas import ChatIn, RepoIn, SearchIn, WikiIn
from embeddings.embedder import get_embedding_model
from loaders.code_loader import read_text
from rag_pipeline.agent import SEARCH_K, ToolError, agent_events, run_tool
from rag_pipeline.generator import LLM, available_providers, get_llm
from rag_pipeline.pipeline import PROJECT_ROOT, RAGPipeline, RAGSettings, Sources, Step, Token
from rag_pipeline.wiki import build_wiki, github_base, wiki_dir
from utils.chunker import chunk_body
from vectorstore.vector_store import StoredChunk

REPO_CACHE = Path(os.getenv("RAG_REPO_CACHE", str(PROJECT_ROOT / ".repos")))
WARM_UP = os.getenv("RAG_WARM_UP", "1") != "0"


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


def sse_answer(events: Iterator[Step | Sources | Token], llm: LLM | None) -> Iterator[bytes]:
    """Encodes answer events as server-sent events; the stream always ends with done or error."""
    search_query, answer = "", []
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


def create_app(  # noqa: PLR0915 (one function registers every route)
    settings: RAGSettings | None = None,
    embedding=None,
    llm_factory: Callable[[str | None, str | None], LLM | None] = default_llm,
    repo_cache: str | Path = REPO_CACHE,
    max_workers: int = 2,
    warm_up: bool = WARM_UP,
    jobs: JobRunner | QueueJobRunner | None = None,
) -> FastAPI:
    settings = settings or RAGSettings()
    jobs = jobs or job_runner(settings, max_workers)
    repos = RepoRegistry(settings, jobs, embedding, repo_cache)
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

    app = FastAPI(title="Codebase RAG Assistant", version="0.2.0", lifespan=lifespan)

    def find_repo(repo_id: str) -> Repo:
        repo = repos.get(repo_id)
        if repo is None:
            raise HTTPException(404, f"No repository with id {repo_id}")
        return repo

    def ready_index(repo_id: str) -> RAGPipeline:
        repo = find_repo(repo_id)
        if repo.pipeline is None:
            busy = repo.status == "indexing"
            raise HTTPException(409, "The first index is still building" if busy else "Index this repository first")
        return repo.pipeline

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "repos": len(repos.all())}

    @app.post("/repos", status_code=201)
    def add_repo(body: RepoIn, response: Response) -> dict:
        try:
            repo, created = repos.add_folder(body.path) if body.path is not None else repos.add_github(body.github_url)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not created:
            response.status_code = 200
        return repo.to_dict()

    @app.get("/repos")
    def list_repos() -> list[dict]:
        return [repo.to_dict() for repo in repos.all()]

    @app.get("/repos/{repo_id}")
    def get_repo(repo_id: str) -> dict:
        return find_repo(repo_id).to_dict()

    @app.post("/repos/{repo_id}/index", status_code=202)
    def index_repo(repo_id: str) -> dict:
        return repos.index(find_repo(repo_id)).to_dict()

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = jobs.get(job_id) or wiki_jobs.get(job_id)
        if job is None:
            raise HTTPException(404, f"No job with id {job_id}")
        return job.to_dict()

    @app.post("/repos/{repo_id}/search")
    def search(repo_id: str, body: SearchIn) -> list[dict]:
        chunks = ready_index(repo_id).retrieve(body.query, body.k)
        return [source_dict(n, chunk) for n, chunk in enumerate(chunks, 1)]

    @app.get("/repos/{repo_id}/files")
    def files(repo_id: str) -> list[dict]:
        languages = indexed_languages(ready_index(repo_id))
        return [{"path": path, "language": languages[path]} for path in sorted(languages)]

    @app.get("/repos/{repo_id}/file")
    def read_file(repo_id: str, path: str) -> dict:
        """One indexed file in full, so a client can show the lines an answer cites."""
        rag = ready_index(repo_id)
        language = indexed_languages(rag).get(path)
        file = rag.codebase_path / path
        text = read_text(file) if language is not None and file.is_file() else None
        if text is None:
            raise HTTPException(404, f"{path} is not a file in the index")
        return {"path": path, "language": language, "content": text.replace("\r\n", "\n")}

    @app.get("/repos/{repo_id}/symbols")
    def symbols(repo_id: str, name: str) -> list[dict]:
        """Where a function, class or method is defined; `name` may be qualified (Class.method) or plain."""
        hits = ready_index(repo_id).ensure_graph().find_symbols(name)
        return [
            {"path": h.path, "name": h.name, "kind": h.kind, "start_line": h.start, "end_line": h.end} for h in hits
        ]

    @app.get("/repos/{repo_id}/symbols/{name}/callers")
    def callers(repo_id: str, name: str) -> list[dict]:
        """Every call of a name in the repo, with the file, line and the definition the call sits in."""
        return [asdict(hit) for hit in ready_index(repo_id).ensure_graph().callers(name)]

    @app.post("/repos/{repo_id}/wiki", status_code=202)
    def start_wiki(repo_id: str, body: WikiIn) -> dict:
        """Writes the repo's wiki in the background: one Markdown page per module with a diagram and summary."""
        repo, rag = find_repo(repo_id), ready_index(repo_id)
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
    def list_wiki(repo_id: str) -> dict:
        find_repo(repo_id)
        folder = wiki_dir(repo_id, repo_cache)
        if not (folder / "index.md").is_file():
            raise HTTPException(404, "No wiki yet: POST /repos/{id}/wiki writes one")
        pages = ["index.md", *sorted(p.relative_to(folder).as_posix() for p in (folder / "modules").rglob("*.md"))]
        return {"folder": str(folder), "pages": pages}

    @app.get("/repos/{repo_id}/wiki/{page:path}")
    def read_wiki_page(repo_id: str, page: str) -> Response:
        find_repo(repo_id)
        folder = wiki_dir(repo_id, repo_cache).resolve()
        target = (folder / page).resolve()
        if not target.is_relative_to(folder) or target.suffix != ".md":
            raise HTTPException(400, "Only wiki pages can be read here")
        if not target.is_file():
            raise HTTPException(404, f"No wiki page {page}")
        return Response(target.read_text(encoding="utf-8"), media_type="text/markdown; charset=utf-8")

    @app.post("/repos/{repo_id}/tools/{name}")
    def tool(repo_id: str, name: str, arguments: Annotated[dict | None, Body()] = None, k: int = SEARCH_K) -> dict:
        """Runs one of the agent's tools (search_code, read_file, list_dir, grep, find_references, who_calls)."""
        return tool_result(ready_index(repo_id), name, arguments or {}, k)

    @app.post("/repos/{repo_id}/chat", responses={200: {"content": {"text/event-stream": {}}}})
    def chat(repo_id: str, body: ChatIn) -> EventSourceResponse:
        """Streams step, sources and token events, then done (or error)."""
        rag = ready_index(repo_id)
        try:
            llm = llm_factory(body.provider, body.model)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        history = [message.model_dump() for message in body.history]
        if body.mode == "agent" and llm is not None:
            events = agent_events(rag, body.question, llm, history, body.k, body.rerank)
        else:
            events = rag.answer_events(body.question, llm, history, body.rewrite_followups, body.k, body.rerank)
        return EventSourceResponse(sse_answer(events, llm))

    return app
