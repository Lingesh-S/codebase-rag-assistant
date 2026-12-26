# rag_pipeline/tracing.py
#
# Sends a trace of every answer to Langfuse over OpenTelemetry: retrieval, tool calls and model calls, with
# their inputs, outputs, timings and token counts. It is on only when LANGFUSE_PUBLIC_KEY and
# LANGFUSE_SECRET_KEY are both set; without them every function here does nothing.

import json
import os
import threading
from base64 import b64encode
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime

DEFAULT_URL = "https://cloud.langfuse.com"
EXPORT_TIMEOUT = 5  # seconds; an unreachable server must not hold up a shutdown
UNSET = object()

_provider = UNSET  # an OpenTelemetry TracerProvider, or None when tracing is off
_lock = threading.Lock()
# Langfuse filters by trace name and session only when every span of the trace carries them.
_trace_attributes: ContextVar[dict] = ContextVar("trace_attributes")


def make_provider(processor):
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider

    # Kept to this module instead of set globally, so other libraries' spans are never sent along.
    provider = TracerProvider(resource=Resource.create({"service.name": "codebase-rag-assistant"}))
    provider.add_span_processor(processor)
    return provider


def _provider_from_env():
    public, secret = os.getenv("LANGFUSE_PUBLIC_KEY"), os.getenv("LANGFUSE_SECRET_KEY")
    if not (public and secret):
        return None
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    url = (os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST") or DEFAULT_URL).rstrip("/")
    headers = {
        "Authorization": "Basic " + b64encode(f"{public}:{secret}".encode()).decode(),
        "x-langfuse-ingestion-version": "4",  # shows traces at once instead of minutes later
    }
    exporter = OTLPSpanExporter(endpoint=f"{url}/api/public/otel/v1/traces", headers=headers, timeout=EXPORT_TIMEOUT)
    return make_provider(BatchSpanProcessor(exporter))  # sends from its own thread


def provider():
    """The tracer provider, built from the environment on first use; None when tracing is off."""
    global _provider  # noqa: PLW0603 (one exporter per process)
    with _lock:
        if _provider is UNSET:
            _provider = _provider_from_env()
        return _provider


def flush() -> None:
    """Sends what is still queued, before the process stops."""
    if provider() is not None:
        provider().force_flush(EXPORT_TIMEOUT * 1000)


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, default=lambda v: asdict(v) if is_dataclass(v) else str(v))


class Observation:
    """One step of a trace; without a span (tracing is off) every method does nothing."""

    def __init__(self, span=None):
        self._span = span

    def set(self, key: str, value) -> None:
        if self._span is not None:
            self._span.set_attribute(f"langfuse.observation.{key}", _json(value))

    def fail(self, exc: BaseException) -> None:
        if self._span is not None:
            from opentelemetry.trace import Status, StatusCode

            self._span.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {exc}"))


@contextmanager
def span(
    name: str, kind: str = "span", input=None, model: str | None = None, session_id: str | None = None
) -> Iterator[Observation]:
    """
    Records the enclosed work as one observation, nested in the one around it if there is one.

    kind is a Langfuse observation type: agent, chain, tool, retriever, generation or span.
    """
    tracer_provider = provider()
    if tracer_provider is None:
        yield Observation()
        return
    from opentelemetry import trace

    shared = _trace_attributes.get({})
    if not trace.get_current_span().get_span_context().is_valid:
        shared = {"langfuse.trace.name": name} | ({"langfuse.session.id": session_id} if session_id else {})
    token = _trace_attributes.set(shared)
    attributes = shared | {"langfuse.observation.type": kind}
    if model:
        attributes["langfuse.observation.model.name"] = model
    tracer = tracer_provider.get_tracer("codebase-rag-assistant")
    try:
        with tracer.start_as_current_span(
            name, attributes=attributes, record_exception=False, set_status_on_exception=False
        ) as current:
            observation = Observation(current)
            if input is not None:
                observation.set("input", input)
            try:
                yield observation
            except Exception as exc:
                observation.fail(exc)
                raise
    finally:
        _trace_attributes.reset(token)


def stream(name: str, items: Iterator, text: Callable = str, **options) -> Iterator:
    """
    Passes items through while recording them as one observation whose output is their joined text.

    A web server may read each item on a different thread, and the current span does not follow a generator
    across threads. So the span lives in a context of its own, and every item is produced inside it.
    """
    if provider() is None:
        yield from items
        return
    context = copy_context()
    scope = span(name, **options)
    observation = context.run(scope.__enter__)
    done = object()
    parts: list[str] = []
    error = None
    try:
        while (item := context.run(next, items, done)) is not done:
            piece = text(item)
            if piece and not parts:
                observation.set("completion_start_time", datetime.now(UTC).isoformat())
            parts.append(piece)
            yield item
    except Exception as exc:
        error = exc
        raise
    finally:
        # Also reached when the reader stops early: ending the inner generators first keeps their spans nested.
        if hasattr(items, "close"):
            context.run(items.close)
        observation.set("output", "".join(parts))
        if error is not None:
            observation.fail(error)
        context.run(scope.__exit__, None, None, None)


def record_usage(input_tokens: int | None, output_tokens: int | None) -> None:
    """Adds a reply's token counts to the model call being recorded, when the provider reports them."""
    if provider() is None:
        return
    from opentelemetry import trace

    counts = {"input": input_tokens, "output": output_tokens}
    counts = {key: count for key, count in counts.items() if count is not None}
    if counts:
        Observation(trace.get_current_span()).set("usage_details", counts)
