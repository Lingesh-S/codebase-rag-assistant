from pathlib import Path

from graph.store import MemoryGraph
from loaders.code_loader import load_codebase
from utils.graph import extract_graph

ROOT = Path(__file__).resolve().parents[1]


def graph_of(folder: Path) -> MemoryGraph:
    graph = MemoryGraph()
    graph.sync(
        [extract_graph(d.metadata["source"], d.page_content, d.metadata["language"]) for d in load_codebase(folder)]
    )
    return graph


def callers(graph: MemoryGraph, name: str) -> list[tuple[str, int, str]]:
    return [(h.path, h.line, h.from_symbol) for h in graph.callers(name)]


def test_who_calls_in_sample_codebase_matches_the_hand_checked_lists():
    graph = graph_of(ROOT / "sample_codebase")

    assert callers(graph, "_require") == [
        ("inventory/service.py", 28, "InventoryService.add_stock"),
        ("inventory/service.py", 40, "InventoryService.remove_stock"),
    ]
    assert callers(graph, "_record") == [
        ("inventory/service.py", 30, "InventoryService.add_stock"),
        ("inventory/service.py", 46, "InventoryService.remove_stock"),
    ]
    assert callers(graph, "InventoryService.add_stock") == [("inventory/cli.py", 37, "main")]
    assert callers(graph, "hash_password") == [("inventory/auth.py", 31, "verify_password")]
    assert callers(graph, "needs_reorder") == [("inventory/service.py", 51, "InventoryService.low_stock_report")]
    assert callers(graph, "value_cents") == [("inventory/service.py", 56, "InventoryService.total_inventory_value")]
    assert callers(graph, "save") == [("inventory/service.py", 67, "InventoryService._record")]
    # resolution is by name, so json.load in the CLI counts as a call of load too
    assert callers(graph, "load") == [
        ("inventory/cli.py", 33, "main"),
        ("inventory/storage.py", 22, "JsonInventoryRepository.__init__"),
    ]
    assert callers(graph, "never_called") == []


def test_sample_codebase_definitions_have_their_exact_lines():
    graph = graph_of(ROOT / "sample_codebase")

    [hit] = graph.find_symbols("InventoryService._require")
    assert (hit.path, hit.kind, hit.start) == ("inventory/service.py", "method", 59)
    assert [h.path for h in graph.find_symbols("InsufficientStockError")] == ["inventory/service.py"]


def test_who_calls_in_this_repo_matches_the_hand_checked_lists():
    graph = graph_of(ROOT / "rag_pipeline")

    assert callers(graph, "open_store") == [("pipeline.py", 105, "RAGPipeline.__init__")]
    assert callers(graph, "extract_graph") == [
        ("pipeline.py", 133, "RAGPipeline._file_graphs"),
        ("wiki.py", 302, "graph_of"),
    ]
