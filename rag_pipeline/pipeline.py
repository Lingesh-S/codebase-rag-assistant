# rag_pipeline/pipeline.py

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from embeddings.embedder import DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANK_MODEL, get_embedding_model, get_reranker
from graph.store import MemoryGraph, PostgresGraph, open_graph
from loaders.code_loader import load_codebase
from rag_pipeline import tracing
from rag_pipeline.generator import (
    LLM,
    MAX_CONTEXT_CHARS,
    SYSTEM_PROMPT,
    build_messages,
    condense_question,
    is_follow_up,
    stream_reply,
)
from retriever.code_retriever import HybridRetriever
from utils.chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunk_documents
from utils.graph import FileGraph, extract_graph
from vectorstore.qdrant_store import QdrantStore
from vectorstore.vector_store import CodeVectorStore, IndexStats, StoredChunk, collection_name_for

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VECTOR_STORES = ("chroma", "qdrant")


@dataclass
class RAGSettings:
    # None keeps the index in memory only.
    persist_dir: str | None = field(
        default_factory=lambda: os.getenv("RAG_PERSIST_DIR", str(PROJECT_ROOT / "chroma_db"))
    )
    # Chroma needs no server, so it suits Streamlit Cloud and offline use; Qdrant is shared by the API and worker.
    vector_store: str = field(default_factory=lambda: os.getenv("RAG_VECTOR_STORE", "chroma"))
    qdrant_url: str = field(default_factory=lambda: os.getenv("QDRANT_URL", "http://127.0.0.1:6333"))
    # Postgres holds the code graph (who defines and calls what); without it the graph stays in memory.
    database_url: str | None = field(default_factory=lambda: os.getenv("RAG_DATABASE_URL") or None)
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    rerank_model: str | None = DEFAULT_RERANK_MODEL  # loaded on first use; None disables reranking
    rerank_top_n: int = 10
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    top_k: int = 6
    candidate_k: int = 20
    retrieval_mode: str = "hybrid"
    max_context_chars: int = MAX_CONTEXT_CHARS


@dataclass
class Answer:
    question: str
    search_query: str
    sources: list[StoredChunk]
    stream: Iterator[str] | None = None  # None in retrieval-only mode (no LLM configured)


# Events from RAGPipeline.answer_events, in the order a client should show them.
@dataclass
class Step:
    label: str


@dataclass
class Sources:
    search_query: str
    chunks: list[StoredChunk]


@dataclass
class Token:
    text: str


def answer_text(event: Step | Sources | Token) -> str:
    return event.text if isinstance(event, Token) else ""


def open_store(settings: RAGSettings, embedding, collection_name: str) -> CodeVectorStore | QdrantStore:
    if settings.vector_store == "chroma":
        return CodeVectorStore(embedding, collection_name, settings.persist_dir)
    if settings.vector_store == "qdrant":
        return QdrantStore(embedding, collection_name, settings.qdrant_url)
    raise ValueError(f"RAG_VECTOR_STORE must be one of {VECTOR_STORES}, not {settings.vector_store!r}")


class RAGPipeline:
    """Index a codebase and answer questions about it with cited sources."""

    def __init__(
        self,
        codebase_path,
        settings: RAGSettings | None = None,
        collection_name: str | None = None,
        embedding=None,
        reranker=None,
    ):
        self.codebase_path = Path(codebase_path).resolve()
        self.settings = settings or RAGSettings()
        if embedding is None:
            embedding = get_embedding_model(self.settings.embedding_model)
        self.store = open_store(
            self.settings, embedding, collection_name or collection_name_for(str(self.codebase_path))
        )
        self.graph = open_graph(self.settings, collection_name or collection_name_for(str(self.codebase_path)))
        self.retriever = HybridRetriever(
            self.store, reranker, candidate_k=self.settings.candidate_k, rerank_top_n=self.settings.rerank_top_n
        )

    def build_knowledge_base(self, progress: Callable[[str, int, int], None] | None = None) -> IndexStats:
        """
        Loads, chunks and indexes the codebase; only new or changed files are re-embedded.

        progress(stage, done, total) is called as work advances, so a UI can show it.
        """
        report = progress or (lambda stage, done, total: None)
        report("Reading files", 0, 0)
        documents = load_codebase(self.codebase_path)
        report("Splitting code", len(documents), len(documents))
        chunks = chunk_documents(documents, self.settings.chunk_size, self.settings.chunk_overlap)
        stats = self.store.sync(chunks, progress=lambda done, total: report("Embedding", done, total))
        report("Building code graph", len(documents), len(documents))
        self.graph.sync(self._file_graphs(documents))
        report("Building keyword index", stats.total_chunks, stats.total_chunks)
        self.retriever.refresh()
        return stats

    @staticmethod
    def _file_graphs(documents) -> list[FileGraph]:
        return [extract_graph(d.metadata["source"], d.page_content, d.metadata["language"]) for d in documents]

    def ensure_graph(self) -> MemoryGraph | PostgresGraph:
        """The code graph, filled from the files when this process has not built it (the worker did the indexing)."""
        if self.graph.counts()["files"] == 0:
            self.graph.sync(self._file_graphs(load_codebase(self.codebase_path)))
        return self.graph

    def retrieve(
        self, query: str, k: int | None = None, rerank: bool = False, path_prefix: str | None = None
    ) -> list[StoredChunk]:
        if rerank and self.retriever.reranker is None and self.settings.rerank_model:
            self.retriever.reranker = get_reranker(self.settings.rerank_model)
        k, mode = k or self.settings.top_k, self.settings.retrieval_mode
        request = {"query": query, "k": k, "mode": mode, "rerank": rerank, "path_prefix": path_prefix}
        with tracing.span("retrieval", "retriever", request) as step:
            chunks = self.retriever.retrieve(query, k, mode, rerank, path_prefix=path_prefix)
            keys = ("source", "start_line", "end_line", "symbol")
            step.set("output", [{key: c.metadata.get(key) for key in keys} | {"score": c.score} for c in chunks])
        return chunks

    def answer_events(
        self,
        question: str,
        llm: LLM | None = None,
        history: list[dict] | None = None,
        rewrite_followups: bool = True,
        k: int | None = None,
        rerank: bool = False,
    ) -> Iterator[Step | Sources | Token]:
        """Yields an answer as it is produced: progress steps, the sources used, then the reply's tokens."""
        events = self._answer_events(question, llm, history, rewrite_followups, k, rerank)
        return tracing.stream("oneshot", events, answer_text, kind="chain", input=question)

    def _answer_events(
        self,
        question: str,
        llm: LLM | None,
        history: list[dict] | None,
        rewrite_followups: bool,
        k: int | None,
        rerank: bool,
    ) -> Iterator[Step | Sources | Token]:
        search_query = question
        if llm is not None and history and rewrite_followups and is_follow_up(question):
            yield Step("Rewriting the follow-up question")
            search_query = condense_question(llm, question, history)
        yield Step("Searching the codebase")
        chunks = self.retrieve(search_query, k, rerank)
        if llm is None:
            yield Sources(search_query, chunks)
            return
        messages, used = build_messages(question, chunks, history, self.settings.max_context_chars)
        yield Sources(search_query, used)
        yield Step("Writing the answer")
        for text in stream_reply(llm, SYSTEM_PROMPT, messages):
            yield Token(text)

    def stream_answer(
        self,
        question: str,
        llm: LLM | None = None,
        history: list[dict] | None = None,
        rewrite_followups: bool = True,
        k: int | None = None,
        rerank: bool = False,
        on_step: Callable[[str], None] | None = None,
    ) -> Answer:
        """Runs answer_events up to the sources and returns them with the reply still to stream."""
        step = on_step or (lambda label: None)
        events = self.answer_events(question, llm, history, rewrite_followups, k, rerank)
        for event in events:
            if isinstance(event, Sources):
                break
            step(event.label)
        answer = Answer(question, event.search_query, event.chunks)
        if llm is not None:
            step(next(events).label)
            answer.stream = (token.text for token in events)
        return answer

    def answer(self, question: str, llm: LLM, history: list[dict] | None = None, **kwargs) -> tuple[str, Answer]:
        result = self.stream_answer(question, llm, history, **kwargs)
        return "".join(result.stream or []), result
