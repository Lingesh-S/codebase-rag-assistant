import pytest

from evaluation import evaluate_retrieval
from tests.conftest import FakeEmbeddings


class KeepOrderReranker:
    def score(self, query, passages):
        return [-i for i in range(len(passages))]


@pytest.mark.parametrize("store", ["chroma", "qdrant"])
def test_benchmark_runs_on_either_store(monkeypatch, capsys, qdrant_memory, store):
    monkeypatch.setattr(evaluate_retrieval, "get_embedding_model", lambda name: FakeEmbeddings())
    monkeypatch.setattr(evaluate_retrieval, "get_reranker", lambda name: KeepOrderReranker())

    evaluate_retrieval.main(["--store", store, "--qdrant-url", ":memory:"])

    out = capsys.readouterr().out
    assert f"store: {store}" in out
    assert "hybrid + rerank" in out
    assert [c.name for c in qdrant_memory.get_collections().collections] == []


def test_the_benchmark_fails_below_its_floors_and_can_skip_the_reranker(monkeypatch, capsys):
    monkeypatch.setattr(evaluate_retrieval, "get_embedding_model", lambda name: FakeEmbeddings())
    monkeypatch.setattr(evaluate_retrieval, "get_reranker", lambda name: pytest.fail("the reranker was loaded"))

    assert evaluate_retrieval.main(["--no-rerank", "--min-hit1", "0", "--min-mrr", "0"]) == 0
    assert "hybrid + rerank" not in capsys.readouterr().out
    assert evaluate_retrieval.main(["--no-rerank", "--min-mrr", "1.01"]) == 1
    assert "hybrid MRR" in capsys.readouterr().err
