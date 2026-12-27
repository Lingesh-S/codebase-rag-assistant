import os
import uuid

import pytest

from api.threads import MemoryThreads, PostgresThreads, open_threads
from rag_pipeline.pipeline import RAGSettings

TEST_DATABASE_URL = os.getenv("RAG_TEST_DATABASE_URL", "postgresql://rag:rag@127.0.0.1:5432/rag")

SOURCE = {"n": 1, "source": "pkg/auth.py", "start_line": 2, "end_line": 4, "symbol": "", "language": "python"}


def postgres_available() -> bool:
    try:
        import psycopg

        psycopg.connect(TEST_DATABASE_URL, connect_timeout=2).close()
    except Exception:
        return False
    return True


@pytest.fixture(params=["memory", "postgres"])
def threads(request):
    if request.param == "memory":
        yield MemoryThreads()
        return
    if not postgres_available():
        pytest.skip("Postgres is not reachable (docker compose -f docker-compose.dev.yml up -d postgres)")
    store = PostgresThreads(TEST_DATABASE_URL)
    yield store
    store.delete_user(store.test_user)


@pytest.fixture
def user(threads):
    # A fresh user per test keeps Postgres runs apart from each other and from real threads.
    threads.test_user = f"test-{uuid.uuid4().hex[:8]}"
    return threads.test_user


def test_a_new_thread_is_empty_and_listed_for_its_repo_only(threads, user):
    thread = threads.create("repo-a", user, "")

    assert threads.get(thread.id, user).messages == []
    assert [t.id for t in threads.in_repo("repo-a", user)] == [thread.id]
    assert threads.in_repo("repo-b", user) == []


def test_messages_keep_their_order_and_sources(threads, user):
    thread = threads.create("repo-a", user, "")

    threads.append(thread.id, "user", "How are passwords hashed?", [])
    threads.append(thread.id, "assistant", "With PBKDF2 [1].", [SOURCE])
    saved = threads.get(thread.id, user)

    assert [(m.role, m.content) for m in saved.messages] == [
        ("user", "How are passwords hashed?"),
        ("assistant", "With PBKDF2 [1]."),
    ]
    assert saved.messages[1].sources == [SOURCE]


def test_an_untitled_thread_takes_its_first_question_as_title(threads, user):
    thread = threads.create("repo-a", user, "")

    threads.append(thread.id, "user", "Where does execution start?\nAnd why?", [])

    assert threads.get(thread.id, user).title == "Where does execution start?"


def test_threads_are_private_to_their_user(threads, user):
    thread = threads.create("repo-a", user, "mine")

    assert threads.get(thread.id, user + "-other") is None
    assert threads.in_repo("repo-a", user + "-other") == []
    assert threads.delete(thread.id, user + "-other") is False
    assert threads.get(thread.id, user) is not None


def test_deleting_a_thread_removes_its_messages(threads, user):
    thread = threads.create("repo-a", user, "")
    threads.append(thread.id, "user", "q", [])

    assert threads.delete(thread.id, user) is True
    assert threads.get(thread.id, user) is None


def test_newest_thread_is_listed_first(threads, user):
    old = threads.create("repo-a", user, "old")
    new = threads.create("repo-a", user, "new")
    threads.append(old.id, "user", "bump", [])  # a new message makes a thread the latest

    assert [t.title for t in threads.in_repo("repo-a", user)] == ["old", "new"]
    assert new.id in {t.id for t in threads.in_repo("repo-a", user)}


def test_postgres_is_used_when_a_database_is_configured(monkeypatch):
    monkeypatch.setattr("api.threads.PostgresThreads", lambda url: ("postgres", url))

    assert open_threads(RAGSettings(database_url="postgresql://x/y")) == ("postgres", "postgresql://x/y")
    assert isinstance(open_threads(RAGSettings(database_url=None)), MemoryThreads)
