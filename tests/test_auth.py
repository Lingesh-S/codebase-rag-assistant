import json
import shutil
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.github_auth import GitHubApp, GitHubClient
from api.threads import MemoryThreads
from rag_pipeline.pipeline import RAGSettings
from tests.conftest import FakeLLM
from tests.test_api import sse_events, wait_for

TOKEN = "gho_test_token_123"
OTHER_TOKEN = "gho_other_token_456"
APP = GitHubApp("client-1", "secret-1", "http://localhost:3000/api/auth/github/callback")


class FakeGitHub:
    """GitHub's OAuth and REST endpoints, enough for sign-in and the private-repo check."""

    def __init__(self):
        self.calls: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:  # noqa: PLR0911 (one return per endpoint)
        self.calls.append(request)
        url = str(request.url)
        if url == "https://github.com/login/oauth/access_token":
            body = parse_qs(request.content.decode())
            assert body["client_id"] == ["client-1"] and body["client_secret"] == ["secret-1"]
            tokens = {"good-code": TOKEN, "other-code": OTHER_TOKEN}
            if body["code"][0] in tokens:
                return httpx.Response(200, json={"access_token": tokens[body["code"][0]], "token_type": "bearer"})
            return httpx.Response(200, json={"error": "bad_verification_code"})
        if request.headers.get("authorization") == f"Bearer {OTHER_TOKEN}" and url.endswith("/user"):
            return httpx.Response(200, json={"login": "mallory", "name": None, "avatar_url": ""})
        if request.headers.get("authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"message": "Bad credentials"})
        if url == "https://api.github.com/user":
            return httpx.Response(200, json={"login": "octo", "name": "Octo Cat", "avatar_url": "https://a/octo.png"})
        if url == "https://api.github.com/repos/octo/secret":
            return httpx.Response(200, json={"full_name": "octo/secret", "private": True})
        if url == "https://api.github.com/repos/pallets/itsdangerous":
            return httpx.Response(200, json={"full_name": "pallets/itsdangerous", "private": False})
        return httpx.Response(404, json={"message": "Not Found"})


@pytest.fixture
def github():
    return FakeGitHub()


@pytest.fixture
def make_auth_client(tmp_path, fake_embeddings, github, codebase, monkeypatch):
    clones = []

    def fake_clone(ref, cache_dir, token=None):
        # Stands in for git: "clones" the test codebase and records which token it was given.
        clones.append((ref.name, token))
        target = tmp_path / "clones" / ref.repo
        if not target.exists():
            shutil.copytree(codebase, target)
        return target

    monkeypatch.setattr("api.repos.clone_or_update", fake_clone)

    def factory(app_config=APP) -> TestClient:
        client = GitHubClient(app_config, httpx.Client(transport=httpx.MockTransport(github))) if app_config else None
        app = create_app(
            RAGSettings(persist_dir=str(tmp_path / "chroma"), rerank_model=None),
            embedding=fake_embeddings,
            llm_factory=lambda provider, model: FakeLLM(),
            repo_cache=tmp_path / "repos",
            warm_up=False,
            github=client,
            threads=MemoryThreads(),
        )
        test_client = TestClient(app, follow_redirects=False)
        test_client.clones = clones
        return test_client

    return factory


@pytest.fixture
def client(make_auth_client):
    with make_auth_client() as test_client:
        yield test_client


def sign_in(client: TestClient, next_path: str = "/", code: str = "good-code") -> httpx.Response:
    login = client.get("/auth/github/login", params={"next": next_path})
    state = parse_qs(urlparse(login.headers["location"]).query)["state"][0]
    return client.get("/auth/github/callback", params={"code": code, "state": state})


def test_me_says_sign_in_is_off_without_credentials(make_auth_client):
    with make_auth_client(app_config=None) as client:
        assert client.get("/auth/me").json() == {"configured": False, "user": None}
        assert client.get("/auth/github/login").status_code == 404


def test_login_sends_the_browser_to_github_with_a_state(client):
    response = client.get("/auth/github/login")

    assert response.status_code == 307
    target = urlparse(response.headers["location"])
    query = parse_qs(target.query)
    assert f"{target.scheme}://{target.netloc}{target.path}" == "https://github.com/login/oauth/authorize"
    assert query["client_id"] == ["client-1"]
    assert query["redirect_uri"] == [APP.redirect_uri]
    assert "repo" in query["scope"][0].split()
    assert len(query["state"][0]) >= 32


def test_callback_signs_in_and_returns_to_the_app(client):
    response = sign_in(client, "/?repo=abc")

    assert response.status_code == 303
    assert response.headers["location"] == "/?repo=abc"
    cookie = response.headers["set-cookie"]
    assert "rag_session=" in cookie and "HttpOnly" in cookie and "samesite=lax" in cookie.lower()
    assert TOKEN not in cookie
    me = client.get("/auth/me").json()
    assert me == {"configured": True, "user": {"login": "octo", "name": "Octo Cat", "avatar_url": "https://a/octo.png"}}


def test_callback_refuses_an_unknown_state(client):
    client.get("/auth/github/login")

    response = client.get("/auth/github/callback", params={"code": "good-code", "state": "forged"})

    assert response.status_code == 400
    assert client.get("/auth/me").json()["user"] is None


def test_a_state_works_only_once(client):
    login = client.get("/auth/github/login")
    state = parse_qs(urlparse(login.headers["location"]).query)["state"][0]
    client.get("/auth/github/callback", params={"code": "good-code", "state": state})

    assert client.get("/auth/github/callback", params={"code": "good-code", "state": state}).status_code == 400


def test_callback_reports_a_rejected_code(client):
    login = client.get("/auth/github/login")
    state = parse_qs(urlparse(login.headers["location"]).query)["state"][0]

    response = client.get("/auth/github/callback", params={"code": "bad", "state": state})

    assert response.status_code == 400
    assert "bad_verification_code" in response.json()["detail"]


@pytest.mark.parametrize("target", ["https://evil.example/", "//evil.example/", "/\\evil.example"])
def test_login_only_returns_to_paths_on_this_site(client, target):
    assert sign_in(client, target).headers["location"] == "/"


def test_logout_ends_the_session(client):
    sign_in(client)

    assert client.post("/auth/logout").status_code == 204
    assert client.get("/auth/me").json()["user"] is None


def test_a_private_repo_indexes_with_the_users_token_after_sign_in(client):
    sign_in(client)

    repo = client.post("/repos", json={"github_url": "https://github.com/octo/secret"}).json()
    job = wait_for(client, client.post(f"/repos/{repo['id']}/index").json()["id"])

    assert repo["private"] is True
    assert job["status"] == "done", job
    assert client.clones == [("octo/secret", TOKEN)]
    search = client.post(f"/repos/{repo['id']}/search", json={"query": "hash password"})
    assert search.status_code == 200 and search.json()


def test_the_token_never_shows_in_repo_or_job_responses(client):
    sign_in(client)
    repo = client.post("/repos", json={"github_url": "https://github.com/octo/secret"}).json()
    job = wait_for(client, client.post(f"/repos/{repo['id']}/index").json()["id"])

    for body in (repo, job, client.get("/repos").json(), client.get(f"/repos/{repo['id']}").json()):
        assert TOKEN not in json.dumps(body)


def test_a_private_repo_is_hidden_from_everyone_else(client, make_auth_client):
    sign_in(client)
    repo_id = client.post("/repos", json={"github_url": "https://github.com/octo/secret"}).json()["id"]
    client.cookies.clear()

    assert client.get("/repos").json() == []
    assert client.get(f"/repos/{repo_id}").status_code == 404
    assert client.post(f"/repos/{repo_id}/index").status_code == 404


def test_a_repo_the_user_cannot_see_on_github_is_refused(client):
    sign_in(client)

    response = client.post("/repos", json={"github_url": "https://github.com/someone/hidden"})

    assert response.status_code == 400
    assert "cannot see" in response.json()["detail"]


def test_a_public_repo_added_while_signed_in_stays_shared(client):
    sign_in(client)
    repo = client.post("/repos", json={"github_url": "https://github.com/pallets/itsdangerous"}).json()
    client.cookies.clear()

    assert repo["private"] is False
    assert [r["id"] for r in client.get("/repos").json()] == [repo["id"]]


def test_public_repos_still_work_without_sign_in(client):
    repo = client.post("/repos", json={"github_url": "https://github.com/pallets/itsdangerous"})

    assert repo.status_code == 201 and repo.json()["private"] is False


def ready_folder(client, codebase) -> str:
    repo_id = client.post("/repos", json={"path": str(codebase)}).json()["id"]
    assert wait_for(client, client.post(f"/repos/{repo_id}/index").json()["id"])["status"] == "done"
    return repo_id


def test_threads_need_sign_in_when_it_is_configured(client, codebase):
    repo_id = ready_folder(client, codebase)

    assert client.get(f"/repos/{repo_id}/threads").status_code == 401
    assert client.post(f"/repos/{repo_id}/threads", json={}).status_code == 401


def test_a_chat_in_a_thread_is_saved_with_its_sources(client, codebase):
    sign_in(client)
    repo_id = ready_folder(client, codebase)
    thread = client.post(f"/repos/{repo_id}/threads", json={}).json()

    body = {"question": "How are passwords hashed?", "mode": "oneshot", "thread_id": thread["id"]}
    events = sse_events(client.post(f"/repos/{repo_id}/chat", json=body).text)
    saved = client.get(f"/threads/{thread['id']}").json()

    assert events[-1][0] == "done"
    assert saved["title"] == "How are passwords hashed?"
    assert [(m["role"], m["content"]) for m in saved["messages"]] == [
        ("user", "How are passwords hashed?"),
        ("assistant", "It hashes passwords with PBKDF2 [1]."),
    ]
    assert saved["messages"][1]["sources"][0]["source"] == dict(events)["sources"]["sources"][0]["source"]
    assert [t["id"] for t in client.get(f"/repos/{repo_id}/threads").json()] == [thread["id"]]


def test_a_follow_up_in_a_thread_gets_the_saved_history(client, codebase, monkeypatch):
    sign_in(client)
    repo_id = ready_folder(client, codebase)
    thread_id = client.post(f"/repos/{repo_id}/threads", json={}).json()["id"]
    seen = []
    original = FakeLLM.stream

    def spy(self, system, messages, max_tokens=None, effort=None):
        seen.append(messages)
        return original(self, system, messages, max_tokens, effort)

    monkeypatch.setattr(FakeLLM, "stream", spy)
    for question in ("How are passwords hashed?", "And where is it called?"):
        body = {"question": question, "mode": "oneshot", "thread_id": thread_id, "rewrite_followups": False}
        client.post(f"/repos/{repo_id}/chat", json=body)

    history = [m["content"] for m in seen[-1][:-1]]
    assert history[:2] == ["How are passwords hashed?", "It hashes passwords with PBKDF2 [1]."]
    assert len(client.get(f"/threads/{thread_id}").json()["messages"]) == 4


def test_another_users_thread_cannot_be_read_or_used(client, codebase):
    sign_in(client)
    repo_id = ready_folder(client, codebase)
    thread_id = client.post(f"/repos/{repo_id}/threads", json={}).json()["id"]
    client.cookies.clear()

    assert client.get(f"/threads/{thread_id}").status_code == 401
    sign_in(client, code="other-code")
    assert client.get("/auth/me").json()["user"]["login"] == "mallory"
    assert client.get(f"/threads/{thread_id}").status_code == 404
    assert client.delete(f"/threads/{thread_id}").status_code == 404
    assert client.post(f"/repos/{repo_id}/chat", json={"question": "q", "thread_id": thread_id}).status_code == 404
    assert client.get(f"/repos/{repo_id}/threads").json() == []


def test_a_signed_in_user_can_delete_their_thread(client, codebase):
    sign_in(client)
    repo_id = ready_folder(client, codebase)
    thread_id = client.post(f"/repos/{repo_id}/threads", json={}).json()["id"]

    assert client.delete(f"/threads/{thread_id}").status_code == 204
    assert client.get(f"/threads/{thread_id}").status_code == 404


def test_a_thread_from_another_repo_is_refused_in_chat(client, codebase, tmp_path):
    sign_in(client)
    repo_id = ready_folder(client, codebase)
    other = tmp_path / "other"
    shutil.copytree(codebase, other)
    other_id = ready_folder(client, other)
    thread_id = client.post(f"/repos/{other_id}/threads", json={}).json()["id"]

    response = client.post(f"/repos/{repo_id}/chat", json={"question": "q", "thread_id": thread_id})

    assert response.status_code == 404


def test_threads_work_without_sign_in_on_a_local_setup(make_auth_client, codebase):
    with make_auth_client(app_config=None) as client:
        repo_id = ready_folder(client, codebase)
        thread = client.post(f"/repos/{repo_id}/threads", json={"title": "notes"})

        assert thread.status_code == 201
        assert client.get(f"/repos/{repo_id}/threads").json()[0]["title"] == "notes"


def test_github_app_reads_its_settings_from_the_environment(monkeypatch):
    for key in ("GITHUB_CLIENT_ID", "GITHUB_CLIENT_SECRET", "GITHUB_REDIRECT_URI"):
        monkeypatch.delenv(key, raising=False)
    assert GitHubApp.from_env() is None

    monkeypatch.setenv("GITHUB_CLIENT_ID", "id")
    monkeypatch.setenv("GITHUB_CLIENT_SECRET", "secret")
    app = GitHubApp.from_env()

    assert (app.client_id, app.client_secret) == ("id", "secret")
    assert app.redirect_uri == "http://127.0.0.1:3000/api/auth/github/callback"
    assert "secret" not in repr(app)
