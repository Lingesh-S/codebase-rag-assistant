import json
import shutil

import pytest

from api.jobs import JobRunner
from api.repos import RepoRegistry
from rag_pipeline.pipeline import RAGSettings
from tests.conftest import FakeEmbeddings
from tests.test_api import indexed, make_client, register, sse_events  # noqa: F401 (make_client is a fixture)
from tests.test_auth import TOKEN, github, make_auth_client, sign_in  # noqa: F401 (fixtures)


@pytest.fixture
def saved(tmp_path):
    return tmp_path / "repos" / "repos.json"


def test_an_indexed_repo_answers_after_a_restart(make_client, codebase):  # noqa: F811
    with make_client() as client:
        repo_id = indexed(client, codebase)
        before = client.get(f"/repos/{repo_id}").json()

    with make_client() as client:
        after = client.get("/repos").json()
        found = client.post(f"/repos/{repo_id}/search", json={"query": "hash password", "k": 3})
        callers = client.get(f"/repos/{repo_id}/symbols", params={"name": "hash_password"})
        chat = client.post(f"/repos/{repo_id}/chat", json={"question": "How are passwords hashed?", "mode": "oneshot"})

    assert after == [before | {"job_id": None}]
    assert found.status_code == 200
    assert "app/auth.py" in [source["source"] for source in found.json()]
    assert callers.json()[0]["path"] == "app/auth.py"
    assert sse_events(chat.text)[-1][0] == "done"


def test_a_repo_that_was_never_indexed_is_remembered_too(make_client, codebase):  # noqa: F811
    with make_client() as client:
        repo_id = register(client, codebase)

    with make_client() as client:
        assert client.get(f"/repos/{repo_id}").json()["status"] == "not_indexed"
        assert client.post(f"/repos/{repo_id}/search", json={"query": "x"}).status_code == 409
        assert indexed(client, codebase) == repo_id


def test_opening_a_remembered_repo_again_does_not_duplicate_it(make_client, codebase):  # noqa: F811
    with make_client() as client:
        indexed(client, codebase)

    with make_client() as client:
        response = client.post("/repos", json={"path": str(codebase)})

        assert response.status_code == 200
        assert response.json()["status"] == "ready"
        assert len(client.get("/repos").json()) == 1


def test_a_deleted_folder_is_forgotten(make_client, codebase):  # noqa: F811
    with make_client() as client:
        indexed(client, codebase)
    shutil.rmtree(codebase)

    with make_client() as client:
        assert client.get("/repos").json() == []


def test_a_folder_outside_the_allowed_root_is_not_restored(make_client, codebase, tmp_path, monkeypatch):  # noqa: F811
    with make_client() as client:
        indexed(client, codebase)
    monkeypatch.setenv("RAG_ALLOWED_ROOT", str(tmp_path / "elsewhere"))

    with make_client() as client:
        assert client.get("/repos").json() == []


def test_an_index_that_is_gone_has_to_be_built_again(make_client, codebase, tmp_path, saved):  # noqa: F811
    registry = RepoRegistry(
        RAGSettings(persist_dir=str(tmp_path / "chroma")), JobRunner(), FakeEmbeddings(), saved=saved
    )
    repo, _ = registry.add_folder(str(codebase))
    record = json.loads(saved.read_text(encoding="utf-8"))
    record["repos"][0]["stats"] = {"total_files": 5, "total_chunks": 9}
    saved.write_text(json.dumps(record), encoding="utf-8")

    with make_client() as client:
        assert client.post(f"/repos/{repo.id}/search", json={"query": "x"}).status_code == 409
        assert client.get(f"/repos/{repo.id}").json()["status"] == "not_indexed"


@pytest.mark.parametrize("content", ["", "{broken", "[]", '{"repos": [{"id": "x"}]}', '{"repos": null}'])
def test_a_damaged_file_does_not_stop_the_api(make_client, codebase, saved, content):  # noqa: F811
    saved.parent.mkdir(parents=True)
    saved.write_text(content, encoding="utf-8")

    with make_client() as client:
        assert client.get("/repos").json() == []
        register(client, codebase)

    with make_client() as client:
        assert len(client.get("/repos").json()) == 1


def test_the_api_works_when_the_file_cannot_be_written(make_client, codebase, saved):  # noqa: F811
    saved.mkdir(parents=True)  # a folder in its place makes every write fail

    with make_client() as client:
        assert indexed(client, codebase)


def test_a_private_repo_stays_with_its_owner_and_the_token_is_not_saved(make_auth_client, saved):  # noqa: F811
    with make_auth_client() as client:
        sign_in(client)
        repo_id = client.post("/repos", json={"github_url": "https://github.com/octo/secret"}).json()["id"]

    assert TOKEN not in saved.read_text(encoding="utf-8")
    with make_auth_client() as client:
        assert client.get(f"/repos/{repo_id}").status_code == 404
        assert client.get("/repos").json() == []
        sign_in(client)
        assert client.get(f"/repos/{repo_id}").json()["private"] is True


def test_a_registry_without_a_file_keeps_repos_in_memory_only(tmp_path, codebase):
    registry = RepoRegistry(RAGSettings(persist_dir=str(tmp_path / "chroma")), JobRunner(), FakeEmbeddings())
    registry.add_folder(str(codebase))

    assert not list(tmp_path.rglob("repos.json"))
