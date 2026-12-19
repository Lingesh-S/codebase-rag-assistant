import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from graph.store import MemoryGraph
from loaders.code_loader import load_codebase
from rag_pipeline.wiki import build_wiki, module_edges, source_link
from tests.conftest import FakeLLM, write
from utils.graph import extract_graph

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def project(tmp_path) -> Path:
    root = tmp_path / "shop"
    write(
        root,
        "app/util.py",
        """
        def helper(x):
            return x + 1


        def fmt(x):
            return str(x)
        """,
    )
    write(
        root,
        "app/service.py",
        """
        from app.util import fmt, helper


        class Service:
            def run(self):
                return fmt(helper(1))
        """,
    )
    write(
        root,
        "app/cli.py",
        """
        from app.service import Service


        def main():
            return Service().run()
        """,
    )
    write(root, "README.md", "# shop\n")
    return root


def graph_of(folder: Path) -> MemoryGraph:
    graph = MemoryGraph()
    graph.sync(
        [extract_graph(d.metadata["source"], d.page_content, d.metadata["language"]) for d in load_codebase(folder)]
    )
    return graph


def links(page: Path) -> list[str]:
    """Targets of the page's relative Markdown links."""
    found = re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", page.read_text(encoding="utf-8"))
    return [target for target in found if "://" not in target]


def test_the_graph_lists_every_symbol_and_reference(project):
    graph = graph_of(project)

    assert {(s.path, s.name) for s in graph.all_symbols()} >= {
        ("app/util.py", "helper"),
        ("app/service.py", "Service.run"),
        ("app/cli.py", "main"),
    }
    assert ("app/service.py", "helper", "call") in {(r.path, r.target, r.kind) for r in graph.all_references()}


def test_module_edges_follow_names_to_the_files_that_define_them(project):
    graph = graph_of(project)

    edges = module_edges(graph.all_symbols(), graph.all_references())

    assert edges[("app/cli.py", "app/service.py")] >= 1
    assert edges[("app/service.py", "app/util.py")] >= 2  # helper and fmt, each imported and called
    assert ("app/util.py", "app/service.py") not in edges


def test_a_name_defined_in_many_files_or_in_the_caller_links_nothing(tmp_path):
    root = tmp_path / "many"
    for name in ("a", "b", "c", "d"):
        write(root, f"{name}.py", "def load():\n    return 1\n")
    write(root, "own.py", "def run():\n    return go()\n\n\ndef go():\n    return 1\n")
    write(root, "user.py", "def use():\n    return load()\n")
    graph = graph_of(root)

    edges = module_edges(graph.all_symbols(), graph.all_references())

    assert edges == {}  # load is too ambiguous to link, go is defined in the caller's own file


def test_build_wiki_writes_an_index_and_one_page_per_module(project, tmp_path):
    out = tmp_path / "wiki"
    llm = FakeLLM("Formats numbers for the service.")

    result = build_wiki(graph_of(project), project, out, llm)

    assert sorted(result.pages) == [
        "index.md",
        "modules/app/cli.py.md",
        "modules/app/service.py.md",
        "modules/app/util.py.md",
    ]
    assert result.failed == []
    index = (out / "index.md").read_text(encoding="utf-8")
    assert "```mermaid" in index
    assert "app/util.py" in index
    page = (out / "modules/app/service.py.md").read_text(encoding="utf-8")
    assert "```mermaid" in page
    assert "Formats numbers for the service." in page
    assert "Service.run" in page
    assert "app/util.py" in page  # a dependency, drawn and listed
    assert "app/cli.py" in page  # a user of this module


def test_every_link_in_the_wiki_points_at_a_page_or_a_real_source_line(project, tmp_path):
    out = tmp_path / "wiki"
    build_wiki(graph_of(project), project, out, FakeLLM())

    for page in out.rglob("*.md"):
        for target in links(page):
            assert (page.parent / target).resolve().exists(), f"{page.name} links to missing {target}"
    page = (out / "modules/app/util.py.md").read_text(encoding="utf-8")
    uri = (project / "app/util.py").as_uri()
    assert f"({uri}#L1-L2)" in page  # helper spans lines 1-2
    assert f"({uri}#L5-L6)" in page


def test_source_links_use_the_github_blob_address_for_a_cloned_repo(project):
    base = "https://github.com/pallets/itsdangerous/blob/HEAD"

    link = source_link(project, "src/its dangerous/signer.py", 10, 20, base)

    assert link == f"{base}/src/its%20dangerous/signer.py#L10-L20"
    assert source_link(project, "app/util.py", 7, 7, None).endswith("app/util.py#L7")


def test_without_a_model_the_pages_still_list_the_code(project, tmp_path):
    out = tmp_path / "wiki"

    result = build_wiki(graph_of(project), project, out, None)

    page = (out / "modules/app/util.py.md").read_text(encoding="utf-8")
    assert "helper" in page and "fmt" in page
    assert "No summary" in page
    assert len(result.pages) == 4


def test_a_model_failure_leaves_a_placeholder_and_the_rest_of_the_wiki(project, tmp_path):
    class Flaky(FakeLLM):
        def stream(self, system, messages, max_tokens=None, effort=None):
            if "app/service.py" in messages[0]["content"]:
                raise RuntimeError("model went away")
            yield from super().stream(system, messages, max_tokens, effort)

    out = tmp_path / "wiki"

    result = build_wiki(graph_of(project), project, out, Flaky("A summary."))

    assert result.failed == ["app/service.py"]
    assert "No summary" in (out / "modules/app/service.py.md").read_text(encoding="utf-8")
    assert "A summary." in (out / "modules/app/util.py.md").read_text(encoding="utf-8")


def test_the_prompt_carries_the_modules_code_and_is_capped(project, tmp_path):
    write(project, "app/big.py", "def big():\n    return 1\n" + "# filler line\n" * 2000)
    llm = FakeLLM()

    build_wiki(graph_of(project), project, tmp_path / "wiki", llm)

    prompts = {m["messages"][0]["content"].split("\n", 1)[0]: m["messages"][0]["content"] for m in llm.calls}
    assert "return fmt(helper(1))" in prompts["Module app/service.py"]
    assert len(prompts["Module app/big.py"]) < 12_000
    assert {call["effort"] for call in llm.calls} == {"low"}  # a thinking model would spend the budget reasoning


def test_progress_is_reported_per_module(project, tmp_path):
    seen = []

    build_wiki(graph_of(project), project, tmp_path / "wiki", None, progress=lambda *step: seen.append(step))

    assert seen[-1] == ("Writing the index", 3, 3)
    assert [s[1] for s in seen if s[0].startswith("Summarising")] == [1, 2, 3]


def test_rebuilding_replaces_pages_of_files_that_no_longer_exist(project, tmp_path):
    out = tmp_path / "wiki"
    build_wiki(graph_of(project), project, out, None)
    (project / "app/cli.py").unlink()

    result = build_wiki(graph_of(project), project, out, None)

    assert "modules/app/cli.py.md" not in result.pages
    assert not (out / "modules/app/cli.py.md").exists()


def test_the_command_line_writes_a_wiki_for_a_folder(project, tmp_path):
    out = tmp_path / "cli-wiki"

    run = subprocess.run(
        [sys.executable, "-m", "rag_pipeline.wiki", "--repo", str(project), "--out", str(out), "--provider", "none"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert run.returncode == 0, run.stderr
    assert (out / "index.md").exists()
    assert (out / "modules/app/service.py.md").exists()


def wait_for(client, job_id: str) -> dict:
    for _ in range(200):
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("the wiki job did not finish")


def test_the_api_builds_a_wiki_in_the_background_and_lists_its_pages(project, tmp_path):
    from fastapi.testclient import TestClient

    from api.app import create_app
    from rag_pipeline.pipeline import RAGSettings
    from tests.conftest import FakeEmbeddings

    app = create_app(
        RAGSettings(persist_dir=str(tmp_path / "api-chroma"), rerank_model=None),
        embedding=FakeEmbeddings(),
        llm_factory=lambda provider, model: None if provider == "none" else FakeLLM("Handles orders."),
        repo_cache=tmp_path / "repos",
        warm_up=False,
    )
    with TestClient(app) as client:
        repo = client.post("/repos", json={"path": str(project)}).json()["id"]
        assert client.post(f"/repos/{repo}/wiki", json={}).status_code == 409  # not indexed yet
        assert client.get(f"/repos/{repo}/wiki").status_code == 404
        client.post(f"/repos/{repo}/index")
        for _ in range(200):
            if client.get(f"/repos/{repo}").json()["status"] == "ready":
                break
            time.sleep(0.05)

        started = client.post(f"/repos/{repo}/wiki", json={})

        assert started.status_code == 202
        job = wait_for(client, started.json()["id"])
        assert job["status"] == "done", job
        listing = client.get(f"/repos/{repo}/wiki").json()
        assert "modules/app/service.py.md" in listing["pages"]
        assert Path(listing["folder"], "index.md").exists()
        assert Path(listing["folder"]).is_relative_to(tmp_path / "repos")
        page = client.get(f"/repos/{repo}/wiki/modules/app/service.py.md")
        assert page.status_code == 200 and "Handles orders." in page.text
        assert client.get(f"/repos/{repo}/wiki/..%2F..%2Fsecret.md").status_code in (400, 404)


def test_a_file_that_only_imports_still_gets_a_page_and_a_place_in_the_diagram(project, tmp_path):
    write(project, "app/__init__.py", "from app.util import helper\n")
    out = tmp_path / "wiki"

    result = build_wiki(graph_of(project), project, out, None)

    assert "modules/app/__init__.py.md" in result.pages
    page = (out / "modules/app/__init__.py.md").read_text(encoding="utf-8")
    assert "app/util.py" in page
    assert "app/__init__.py" in (out / "index.md").read_text(encoding="utf-8")
