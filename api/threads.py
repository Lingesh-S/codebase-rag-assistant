# api/threads.py
#
# Saved chat threads: each belongs to one user and one repo and keeps its messages with the sources
# each answer cited. Postgres holds them when RAG_DATABASE_URL is set; otherwise they live in memory
# for as long as the API runs.

import json
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

TITLE_LENGTH = 80

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_threads (
    id text PRIMARY KEY,
    repo text NOT NULL,
    user_login text NOT NULL,
    title text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS chat_threads_lookup ON chat_threads (user_login, repo, updated_at DESC);
CREATE TABLE IF NOT EXISTS chat_messages (
    thread_id text NOT NULL REFERENCES chat_threads (id) ON DELETE CASCADE,
    seq integer NOT NULL,
    role text NOT NULL,
    content text NOT NULL,
    sources jsonb NOT NULL DEFAULT '[]',
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (thread_id, seq)
);
"""


def title_from(question: str) -> str:
    first_line = question.strip().splitlines()[0] if question.strip() else ""
    return first_line[:TITLE_LENGTH]


@dataclass
class Message:
    role: str  # user or assistant
    content: str
    sources: list[dict] = field(default_factory=list)


@dataclass
class Thread:
    id: str
    repo: str
    user: str
    title: str
    created_at: str
    updated_at: str
    messages: list[Message] = field(default_factory=list)

    def summary(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k not in ("messages", "user")} | {
            "message_count": len(self.messages)
        }

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k != "user"}


def stamp() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


class MemoryThreads:
    """Threads in this process; the default when no database is configured."""

    def __init__(self):
        self._threads: dict[str, Thread] = {}
        self._lock = threading.Lock()

    def create(self, repo: str, user: str, title: str) -> Thread:
        now = stamp()
        thread = Thread(uuid.uuid4().hex, repo, user, title[:TITLE_LENGTH], now, now)
        with self._lock:
            self._threads[thread.id] = thread
        return thread

    def in_repo(self, repo: str, user: str) -> list[Thread]:
        mine = [t for t in self._threads.values() if t.repo == repo and t.user == user]
        return sorted(mine, key=lambda t: t.updated_at, reverse=True)

    def get(self, thread_id: str, user: str) -> Thread | None:
        thread = self._threads.get(thread_id)
        return thread if thread and thread.user == user else None

    def append(self, thread_id: str, role: str, content: str, sources: list[dict]) -> None:
        with self._lock:
            thread = self._threads[thread_id]
            thread.messages.append(Message(role, content, list(sources)))
            if not thread.title and role == "user":
                thread.title = title_from(content)
            thread.updated_at = stamp()

    def delete(self, thread_id: str, user: str) -> bool:
        with self._lock:
            if self.get(thread_id, user) is None:
                return False
            del self._threads[thread_id]
            return True

    def delete_user(self, user: str) -> None:
        with self._lock:
            for thread_id in [t.id for t in self._threads.values() if t.user == user]:
                del self._threads[thread_id]


class PostgresThreads:
    """Threads in Postgres, shared by every API process and kept across restarts."""

    def __init__(self, url: str):
        self.url = url
        with self._connect() as conn:
            conn.execute(SCHEMA)

    def _connect(self):
        import psycopg

        return psycopg.connect(self.url)

    @staticmethod
    def _thread(row, messages=()) -> Thread:
        thread_id, repo, user, title, created, updated = row
        return Thread(thread_id, repo, user, title, created.isoformat(), updated.isoformat(), list(messages))

    def create(self, repo: str, user: str, title: str) -> Thread:
        with self._connect() as conn:
            row = conn.execute(
                "INSERT INTO chat_threads (id, repo, user_login, title) VALUES (%s, %s, %s, %s)"
                " RETURNING id, repo, user_login, title, created_at, updated_at",
                (uuid.uuid4().hex, repo, user, title[:TITLE_LENGTH]),
            ).fetchone()
        return self._thread(row)

    def in_repo(self, repo: str, user: str) -> list[Thread]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT t.id, t.repo, t.user_login, t.title, t.created_at, t.updated_at, count(m.seq)"
                " FROM chat_threads t LEFT JOIN chat_messages m ON m.thread_id = t.id"
                " WHERE t.repo = %s AND t.user_login = %s GROUP BY t.id ORDER BY t.updated_at DESC",
                (repo, user),
            ).fetchall()
        # The summary only needs the count, so stand-in messages carry it instead of loading every message.
        return [self._thread(row[:6], [Message("", "")] * row[6]) for row in rows]

    def get(self, thread_id: str, user: str) -> Thread | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, repo, user_login, title, created_at, updated_at FROM chat_threads"
                " WHERE id = %s AND user_login = %s",
                (thread_id, user),
            ).fetchone()
            if row is None:
                return None
            messages = conn.execute(
                "SELECT role, content, sources FROM chat_messages WHERE thread_id = %s ORDER BY seq", (thread_id,)
            ).fetchall()
        return self._thread(row, [Message(role, content, sources) for role, content, sources in messages])

    def append(self, thread_id: str, role: str, content: str, sources: list[dict]) -> None:
        with self._connect() as conn:
            # Lock the thread row so two answers finishing at once still get distinct positions.
            conn.execute("SELECT 1 FROM chat_threads WHERE id = %s FOR UPDATE", (thread_id,))
            conn.execute(
                "INSERT INTO chat_messages (thread_id, seq, role, content, sources)"
                " SELECT %s, coalesce(max(seq), 0) + 1, %s, %s, %s FROM chat_messages WHERE thread_id = %s",
                (thread_id, role, content, json.dumps(sources), thread_id),
            )
            conn.execute(
                "UPDATE chat_threads SET updated_at = clock_timestamp(),"
                " title = CASE WHEN title = '' AND %s = 'user' THEN %s ELSE title END WHERE id = %s",
                (role, title_from(content), thread_id),
            )

    def delete(self, thread_id: str, user: str) -> bool:
        with self._connect() as conn:
            deleted = conn.execute(
                "DELETE FROM chat_threads WHERE id = %s AND user_login = %s", (thread_id, user)
            ).rowcount
        return deleted > 0

    def delete_user(self, user: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chat_threads WHERE user_login = %s", (user,))


def open_threads(settings) -> MemoryThreads | PostgresThreads:
    if settings.database_url:
        return PostgresThreads(settings.database_url)
    return MemoryThreads()
