import os
import uuid

import pytest

from graph.store import MemoryGraph, PostgresGraph, open_graph
from rag_pipeline.pipeline import RAGSettings
from utils.graph import extract_graph

TEST_DATABASE_URL = os.getenv("RAG_TEST_DATABASE_URL", "postgresql://rag:rag@127.0.0.1:5432/rag")

CART = "class Cart:\n    def total(self):\n        return 1\n\n    def add(self):\n        return self.total()\n"
SHOP = "from cart import Cart\n\n\ndef checkout():\n    cart = Cart()\n    cart.add()\n    return cart.total()\n"
OTHER = "def total():\n    return 0\n\n\ndef report():\n    return total()\n"


def graphs(**files):
    return [extract_graph(f"{name}.py", text, "python") for name, text in files.items()]


def postgres_available() -> bool:
    try:
        import psycopg

        psycopg.connect(TEST_DATABASE_URL, connect_timeout=2).close()
    except Exception:
        return False
    return True


@pytest.fixture(params=["memory", "postgres"])
def graph(request):
    if request.param == "memory":
        yield MemoryGraph()
        return
    if not postgres_available():
        pytest.skip("Postgres is not reachable (docker compose -f docker-compose.dev.yml up -d postgres)")
    store = PostgresGraph(TEST_DATABASE_URL, f"test-{uuid.uuid4().hex[:8]}")
    yield store
    store.reset()


def where(hits):
    return [(h.path, h.line, h.from_symbol) for h in hits]


def test_callers_name_the_file_line_and_enclosing_symbol(graph):
    graph.sync(graphs(cart=CART, shop=SHOP))
    assert where(graph.callers("Cart.add")) == [("shop.py", 6, "checkout")]
    assert where(graph.callers("add")) == [("shop.py", 6, "checkout")]
    assert where(graph.callers("total")) == [("cart.py", 6, "Cart.add"), ("shop.py", 7, "checkout")]


def test_callers_only_count_calls_not_imports_or_definitions(graph):
    graph.sync(graphs(cart=CART, shop=SHOP))
    assert where(graph.callers("Cart")) == [("shop.py", 5, "checkout")]
    assert [h.kind for h in graph.references("Cart")] == ["import", "call"]


def test_find_symbols_matches_qualified_and_short_names(graph):
    graph.sync(graphs(cart=CART, other=OTHER))
    assert [(s.path, s.name, s.kind, s.start, s.end) for s in graph.find_symbols("total")] == [
        ("cart.py", "Cart.total", "method", 2, 3),
        ("other.py", "total", "function", 1, 2),
    ]
    assert [s.name for s in graph.find_symbols("Cart.total")] == ["Cart.total"]
    assert graph.find_symbols("missing") == []


def test_sync_only_replaces_changed_files_and_drops_removed_ones(graph):
    first = graphs(cart=CART, shop=SHOP, other=OTHER)
    assert graph.sync(first).changed == 3
    assert graph.sync(first).changed == 0

    edited = graphs(cart=CART, shop=SHOP.replace("cart.add()", "pass"))
    stats = graph.sync(edited)
    assert (stats.changed, stats.removed) == (1, 1)
    assert graph.callers("add") == []
    assert graph.find_symbols("report") == []
    assert graph.counts() == {"files": 2, "symbols": 4, "references": 4}


def test_reset_empties_the_graph(graph):
    graph.sync(graphs(cart=CART))
    graph.reset()
    assert graph.counts() == {"files": 0, "symbols": 0, "references": 0}


def test_repos_do_not_see_each_other():
    if not postgres_available():
        pytest.skip("Postgres is not reachable")
    one = PostgresGraph(TEST_DATABASE_URL, f"test-{uuid.uuid4().hex[:8]}")
    two = PostgresGraph(TEST_DATABASE_URL, f"test-{uuid.uuid4().hex[:8]}")
    try:
        one.sync(graphs(cart=CART))
        assert two.find_symbols("Cart") == []
        assert two.sync(graphs(shop=SHOP)).changed == 1
        assert one.counts()["files"] == 1
    finally:
        one.reset()
        two.reset()


def test_open_graph_follows_the_settings(monkeypatch):
    assert isinstance(open_graph(RAGSettings(database_url=None), "repo"), MemoryGraph)
    monkeypatch.setattr("graph.store.PostgresGraph", lambda url, repo: ("postgres", url, repo))
    assert open_graph(RAGSettings(database_url="postgresql://x/y"), "repo") == ("postgres", "postgresql://x/y", "repo")
