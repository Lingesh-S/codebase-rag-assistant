import json

import pytest

from evaluation import evaluate_answers
from evaluation.evaluate_answers import RetrievalLLM, score
from graph.store import MemoryGraph
from loaders.code_loader import load_codebase
from rag_pipeline.generator import ToolCall, ToolTurn
from rag_pipeline.pipeline import RAGSettings
from tests.conftest import FakeEmbeddings, ScriptedLLM
from utils.graph import extract_graph


def test_score_counts_expected_files_and_valid_citations():
    sources = ["a.py", "b.py", "notes.md"]

    result = score("Uses a [1] and b [2], see [3] and [9][?].", sources, ["a.py", "b.py", "c.py"], ["d.py"])

    assert result["citations"] == 5
    assert result["valid_citations"] == 2  # [3] is irrelevant, [9] does not exist, [?] was already invalid
    assert result["file_recall"] == 2 / 3
    assert result["cited_files"] == ["a.py", "b.py", "notes.md"]


def test_score_of_an_answer_without_citations_is_zero():
    assert score("No idea.", ["a.py"], ["a.py"])["file_recall"] == 0


def test_question_set_names_files_that_exist():
    cases = json.loads((evaluate_answers.ROOT / "evaluation" / "agent_questions.json").read_text(encoding="utf-8"))

    assert len(cases) == 14
    for case in cases:
        folder = evaluate_answers.ROOT / case["repo"]
        for path in case["expected_files"] + case["related_files"]:
            assert (folder / path).is_file(), path


def test_both_modes_run_and_are_scored():
    cases = [
        {
            "repo": "sample_codebase",
            "question": "How is the total inventory value computed?",
            "expected_files": ["inventory/service.py", "inventory/models.py"],
        }
    ]
    turns = [
        ToolTurn("", [ToolCall("c1", "read_file", {"path": "inventory/service.py", "start_line": 54, "end_line": 57})]),
        ToolTurn("", [ToolCall("c2", "read_file", {"path": "inventory/models.py", "start_line": 38, "end_line": 40})]),
        ToolTurn("It sums value_cents [1] from each product [2].", []),
    ]
    llm = ScriptedLLM(turns, reply="It sums prices [1].")

    results = evaluate_answers.evaluate(
        cases, llm, settings=RAGSettings(persist_dir=None, rerank_model=None), embedding=FakeEmbeddings()
    )

    agent = results["agent"]
    assert agent["summary"]["file_recall"] == 1.0
    assert agent["summary"]["citation_validity"] == 1.0
    assert agent["rows"][0]["steps"] == [
        "Reading inventory/service.py lines 54-57",
        "Reading inventory/models.py lines 38-40",
    ]
    assert results["oneshot"]["summary"]["questions"] == 1
    assert results["oneshot"]["rows"][0]["answer"] == "It sums prices [1]."


# Caller files checked by hand against the source; the graph must give exactly these, not similar-looking ones.
WHO_CALLS = {
    ("build_index", "."): {"api/repos.py", "api/worker.py"},
    ("ensure_graph", "."): {"api/app.py", "rag_pipeline/agent.py"},
    ("needs_reorder", "sample_codebase"): {"inventory/service.py"},
    ("low_stock_report", "sample_codebase"): {"inventory/cli.py"},
}


@pytest.mark.parametrize(("name", "repo"), list(WHO_CALLS))
def test_who_calls_questions_match_the_graph_exactly(name, repo):
    graph = MemoryGraph()
    docs = [d for d in load_codebase(evaluate_answers.ROOT / repo) if d.metadata["language"] != "markdown"]
    graph.sync([extract_graph(d.metadata["source"], d.page_content, d.metadata["language"]) for d in docs])

    callers = {hit.path for hit in graph.callers(name) if not hit.path.startswith(("tests/", "venv/"))}

    assert callers == WHO_CALLS[(name, repo)]
    cases = json.loads((evaluate_answers.ROOT / "evaluation" / "agent_questions.json").read_text(encoding="utf-8"))
    case = next(c for c in cases if c["repo"] == repo and name in c["question"])
    assert case["kind"] == "who_calls"
    assert callers <= set(case["expected_files"])


# ---- Scoring without a model (what CI runs) ------------------------------------------------


def test_the_retrieval_model_cites_every_passage_the_tools_found():
    case = {
        "repo": "sample_codebase",
        "question": "What calls needs_reorder, and where is it defined?",
        "expected_files": ["inventory/service.py", "inventory/models.py"],
        "related_files": ["inventory/cli.py"],
    }

    results = evaluate_answers.evaluate([case], RetrievalLLM(), embedding=FakeEmbeddings())

    row = results["agent"]["rows"][0]
    assert row["steps"][:2] == ["Finding callers of needs_reorder", "Finding references to needs_reorder"]
    assert row["steps"][2].startswith("Searching: What calls needs_reorder")
    assert row["file_recall"] == 1.0
    assert row["citations"] == len(row["sources"])
    oneshot = results["oneshot"]["rows"][0]
    assert oneshot["citations"] == len(oneshot["sources"]) > 0


@pytest.fixture
def run_main(monkeypatch, tmp_path):
    case = {
        "repo": "sample_codebase",
        "question": "Who calls low_stock_report?",
        "expected_files": ["inventory/cli.py"],
    }
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([case]), encoding="utf-8")
    monkeypatch.setattr(evaluate_answers, "get_embedding_model", lambda name: FakeEmbeddings())
    return lambda *args: evaluate_answers.main(["--questions", str(questions), "--provider", "retrieval", *args])


def test_scores_at_or_above_the_floors_pass(run_main):
    assert run_main("--modes", "agent", "--min-recall", "1.0", "--min-validity", "0.01") == 0


def test_a_score_below_its_floor_fails_the_run(run_main, capsys):
    assert run_main("--modes", "agent", "--min-validity", "1.01") == 1

    assert "agent valid citations" in capsys.readouterr().err


def test_a_kept_index_is_reused_by_the_next_run(run_main, monkeypatch, tmp_path):
    index = str(tmp_path / "index")
    assert run_main("--modes", "agent", "--index-dir", index) == 0
    embedded = []

    class Counting(FakeEmbeddings):
        def embed_documents(self, texts):
            embedded.extend(texts)
            return super().embed_documents(texts)

    monkeypatch.setattr(evaluate_answers, "get_embedding_model", lambda name: Counting())
    assert run_main("--modes", "agent", "--index-dir", index) == 0
    assert embedded == []
