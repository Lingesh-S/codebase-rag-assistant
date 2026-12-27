import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from api.app import create_app
from rag_pipeline import tracing
from rag_pipeline.agent import ToolError, agent_events, run_tool
from rag_pipeline.generator import OllamaLLM, ToolCall, ToolTurn, stream_reply
from rag_pipeline.pipeline import RAGSettings
from rag_pipeline.wiki import build_wiki
from tests.conftest import FakeLLM, ScriptedLLM

SEARCH = ToolCall("call_1", "search_code", {"query": "password hashing"})


class StartOrder(SimpleSpanProcessor):
    """Remembers the order spans started in: the Windows clock is too coarse to sort them by start time."""

    def __init__(self, exporter):
        super().__init__(exporter)
        self.started = exporter.started = []

    def on_start(self, span, parent_context=None):
        self.started.append(span.context.span_id)


@pytest.fixture
def exported(monkeypatch):
    exporter = InMemorySpanExporter()
    monkeypatch.setattr(tracing, "_provider", tracing.make_provider(StartOrder(exporter)))
    return exporter


@pytest.fixture
def rag(make_rag, codebase):
    pipeline = make_rag(codebase)
    pipeline.build_knowledge_base()
    return pipeline


def tree(exporter) -> list[tuple[str, str | None]]:
    """(name, parent name) of every finished span, in the order they started."""
    spans = sorted(exporter.get_finished_spans(), key=lambda s: exporter.started.index(s.context.span_id))
    names = {s.context.span_id: s.name for s in spans}
    return [(s.name, names[s.parent.span_id] if s.parent else None) for s in spans]


def one(exporter, name):
    return next(s for s in exporter.get_finished_spans() if s.name == name)


def value(span, key):
    return json.loads(span.attributes[f"langfuse.observation.{key}"])


# ---- What a trace holds --------------------------------------------------------------------


def test_an_agent_answer_is_one_trace_of_tools_retrieval_and_model_calls(rag, exported):
    llm = ScriptedLLM([ToolTurn("", [SEARCH]), ToolTurn("PBKDF2 [1].", [])])

    list(agent_events(rag, "How are passwords hashed?", llm))

    assert tree(exported) == [
        ("agent", None),
        ("llm", "agent"),
        ("search_code", "agent"),
        ("retrieval", "search_code"),
        ("llm", "agent"),
    ]
    assert len({s.context.trace_id for s in exported.get_finished_spans()}) == 1
    agent, tool, retrieval = one(exported, "agent"), one(exported, "search_code"), one(exported, "retrieval")
    kinds = [s.attributes["langfuse.observation.type"] for s in (agent, tool, retrieval)]
    assert kinds == ["agent", "tool", "retriever"]
    assert value(agent, "input") == "How are passwords hashed?"
    assert value(agent, "output") == "PBKDF2 [1]."
    assert value(tool, "input") == {"query": "password hashing"}
    assert "def hash_password" in value(tool, "output")
    assert value(retrieval, "output")[0]["source"] == "app/auth.py"


def test_a_model_call_records_the_model_messages_and_reply(rag, exported):
    list(rag.answer_events("How are passwords hashed?", FakeLLM("PBKDF2 [1].")))

    assert tree(exported) == [("oneshot", None), ("retrieval", "oneshot"), ("llm", "oneshot")]
    llm = one(exported, "llm")
    assert llm.attributes["langfuse.observation.type"] == "generation"
    assert llm.attributes["langfuse.observation.model.name"] == "fake-model"
    assert [m["role"] for m in value(llm, "input")] == ["system", "user"]
    assert value(llm, "output") == "PBKDF2 [1]."
    assert "langfuse.observation.completion_start_time" in llm.attributes


def test_the_tool_calls_a_model_asks_for_are_its_output(rag, exported):
    llm = ScriptedLLM([ToolTurn("", [SEARCH], raw=object()), ToolTurn("PBKDF2 [1].", [])])

    list(agent_events(rag, "How are passwords hashed?", llm))

    first, second = [s for s in exported.get_finished_spans() if s.name == "llm"]
    asked = [{"name": "search_code", "arguments": {"query": "password hashing"}}]
    assert value(first, "output") == {"text": "", "tool_calls": asked}
    assert value(second, "input")[2]["tool_calls"] == asked


def test_token_counts_land_on_the_model_call(exported):
    llm = OllamaLLM.__new__(OllamaLLM)
    llm.model, llm.temperature, llm.max_tokens, llm.num_ctx, llm.keep_alive = "m", 0.2, 10, 100, "1m"
    parts = [
        SimpleNamespace(message=SimpleNamespace(content="Hi")),
        SimpleNamespace(message=SimpleNamespace(content=""), prompt_eval_count=12, eval_count=3),
    ]
    llm.client = SimpleNamespace(chat=lambda **kwargs: iter(parts))

    assert "".join(stream_reply(llm, "system", [{"role": "user", "content": "x"}])) == "Hi"

    assert value(one(exported, "llm"), "usage_details") == {"input": 12, "output": 3}


def test_a_failed_model_call_is_marked_and_still_raises(rag, exported):
    class Crashes(FakeLLM):
        def stream(self, system, messages, max_tokens=None, effort=None):
            yield "partial"
            raise RuntimeError("model crashed")

    with pytest.raises(RuntimeError, match="model crashed"):
        list(rag.answer_events("How are passwords hashed?", Crashes()))

    for name in ("llm", "oneshot"):
        span = one(exported, name)
        assert span.status.status_code is StatusCode.ERROR
        assert "model crashed" in span.status.description
        assert value(span, "output") == "partial"


def test_a_bad_tool_call_is_marked_as_an_error(rag, exported):
    with pytest.raises(ToolError):
        run_tool(rag, "read_file", {"path": "../.env"})

    assert one(exported, "read_file").status.status_code is StatusCode.ERROR


def test_an_answer_the_reader_abandons_still_ends_its_trace(rag, exported):
    events = rag.answer_events("How are passwords hashed?", FakeLLM())
    while not hasattr(next(events), "text"):
        pass
    events.close()

    assert ("oneshot", None) in tree(exported)
    assert ("llm", "oneshot") in tree(exported)


def test_a_wiki_is_one_trace(rag, codebase, tmp_path, exported):
    build_wiki(rag.ensure_graph(), codebase, tmp_path / "wiki", FakeLLM("A module."))

    spans = tree(exported)
    assert spans[0] == ("wiki", None)
    assert set(spans[1:]) == {("llm", "wiki")}


# ---- Requests to the API -------------------------------------------------------------------


@pytest.fixture
def client(tmp_path, codebase, fake_embeddings):
    llm = ScriptedLLM([ToolTurn("", [SEARCH]), ToolTurn("PBKDF2 [1].", [])])
    app = create_app(
        RAGSettings(persist_dir=str(tmp_path / "chroma"), rerank_model=None),
        embedding=fake_embeddings,
        llm_factory=lambda provider, model: None if provider == "none" else llm,
        repo_cache=tmp_path / "repos",
        warm_up=False,
    )
    with TestClient(app) as http:
        repo_id = http.post("/repos", json={"path": str(codebase)}).json()["id"]
        job = http.post(f"/repos/{repo_id}/index").json()
        while http.get(f"/jobs/{job['id']}").json()["status"] in ("queued", "running"):
            pass
        http.repo = f"/repos/{repo_id}"
        yield http


def test_a_chat_request_is_one_trace_grouped_by_its_thread(client, exported):
    thread = client.post(f"{client.repo}/threads").json()["id"]

    client.post(f"{client.repo}/chat", json={"question": "How are passwords hashed?", "thread_id": thread})

    # The stream is read from several threads, so this also checks the nesting survives thread switches.
    assert tree(exported) == [
        ("chat", None),
        ("agent", "chat"),
        ("llm", "agent"),
        ("search_code", "agent"),
        ("retrieval", "search_code"),
        ("llm", "agent"),
    ]
    for span in exported.get_finished_spans():
        assert span.attributes["langfuse.session.id"] == thread
        assert span.attributes["langfuse.trace.name"] == "chat"
    assert value(one(exported, "chat"), "output") == "PBKDF2 [1]."


def test_search_tool_and_retrieval_only_requests_are_traced(client, exported):
    client.post(f"{client.repo}/search", json={"query": "cart"})
    client.post(f"{client.repo}/tools/grep", json={"pattern": "def "})
    client.post(f"{client.repo}/chat", json={"question": "Where is the cart?", "provider": "none"})

    roots = [name for name, parent in tree(exported) if parent is None]
    assert roots == ["retrieval", "grep", "chat"]


# ---- Switching it on -----------------------------------------------------------------------


def test_tracing_is_off_without_both_keys(rag, monkeypatch):
    monkeypatch.setattr(tracing, "_provider", tracing.UNSET)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")

    assert tracing.provider() is None
    assert [type(e).__name__ for e in rag.answer_events("cart", FakeLLM("Hi"))][-1] == "Token"


def test_spans_reach_the_langfuse_endpoint_with_the_keys(monkeypatch):
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    received = []

    class Langfuse(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, self.headers, body))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Langfuse)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(tracing, "_provider", tracing.UNSET)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", f"http://127.0.0.1:{server.server_port}/")
    try:
        with tracing.span("retrieval", "retriever", {"query": "cart"}):
            pass
        tracing.flush()
        tracing.provider().shutdown()
    finally:
        server.shutdown()
        server.server_close()

    path, headers, body = received[0]
    assert path == "/api/public/otel/v1/traces"
    assert headers["Authorization"] == "Basic " + base64.b64encode(b"pk-lf-test:sk-lf-test").decode()
    sent = ExportTraceServiceRequest.FromString(body)
    assert sent.resource_spans[0].scope_spans[0].spans[0].name == "retrieval"
