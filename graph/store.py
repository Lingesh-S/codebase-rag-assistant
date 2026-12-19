# graph/store.py
#
# The code graph: where each symbol is defined and what references it, kept per repo. Postgres holds it
# when RAG_DATABASE_URL is set (shared by the API and the index worker); otherwise an in-memory copy
# serves a single process. Names are resolved by their last part, so `total` and `Cart.total` both find
# the calls to a method called total, whatever object it is called on.

from dataclasses import dataclass

from utils.graph import FileGraph

SCHEMA = """
CREATE TABLE IF NOT EXISTS code_files (
    repo text NOT NULL,
    path text NOT NULL,
    file_hash text NOT NULL,
    PRIMARY KEY (repo, path)
);
CREATE TABLE IF NOT EXISTS code_symbols (
    repo text NOT NULL,
    path text NOT NULL,
    name text NOT NULL,
    kind text NOT NULL,
    start_line integer NOT NULL,
    end_line integer NOT NULL
);
CREATE INDEX IF NOT EXISTS code_symbols_lookup ON code_symbols (repo, name);
CREATE INDEX IF NOT EXISTS code_symbols_file ON code_symbols (repo, path);
CREATE TABLE IF NOT EXISTS code_references (
    repo text NOT NULL,
    path text NOT NULL,
    from_symbol text NOT NULL,
    target text NOT NULL,
    line integer NOT NULL,
    kind text NOT NULL
);
CREATE INDEX IF NOT EXISTS code_references_lookup ON code_references (repo, target);
CREATE INDEX IF NOT EXISTS code_references_file ON code_references (repo, path);
"""


@dataclass
class SymbolHit:
    path: str
    name: str
    kind: str
    start: int
    end: int


@dataclass
class RefHit:
    path: str
    line: int
    from_symbol: str  # the definition the reference sits in, "" at module level
    target: str
    kind: str  # call, import or reference


@dataclass
class SyncStats:
    changed: int  # files added or rewritten
    removed: int


def short_name(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def matches(symbol: str, name: str) -> bool:
    return symbol == name or symbol.endswith("." + name)


class MemoryGraph:
    """The graph of one repo in this process; the default when no database is configured."""

    def __init__(self):
        self._files: dict[str, FileGraph] = {}

    def sync(self, graphs: list[FileGraph]) -> SyncStats:
        wanted = {g.path: g for g in graphs}
        removed = [path for path in self._files if path not in wanted]
        changed = [g for g in graphs if g.path not in self._files or self._files[g.path].file_hash != g.file_hash]
        for path in removed:
            del self._files[path]
        for graph in changed:
            self._files[graph.path] = graph
        return SyncStats(len(changed), len(removed))

    def find_symbols(self, name: str) -> list[SymbolHit]:
        hits = [
            SymbolHit(g.path, s.name, s.kind, s.start, s.end)
            for g in self._files.values()
            for s in g.symbols
            if matches(s.name, name)
        ]
        return sorted(hits, key=lambda h: (h.path, h.start, h.name))

    def references(self, name: str, kind: str | None = None) -> list[RefHit]:
        target = short_name(name)
        hits = [
            RefHit(g.path, r.line, r.from_symbol, r.target, r.kind)
            for g in self._files.values()
            for r in g.references
            if r.target == target and kind in (None, r.kind)
        ]
        return sorted(hits, key=lambda h: (h.path, h.line, h.from_symbol))

    def callers(self, name: str) -> list[RefHit]:
        return self.references(name, "call")

    def all_symbols(self) -> list[SymbolHit]:
        hits = [SymbolHit(g.path, s.name, s.kind, s.start, s.end) for g in self._files.values() for s in g.symbols]
        return sorted(hits, key=lambda h: (h.path, h.start, h.name))

    def all_references(self) -> list[RefHit]:
        hits = [
            RefHit(g.path, r.line, r.from_symbol, r.target, r.kind) for g in self._files.values() for r in g.references
        ]
        return sorted(hits, key=lambda h: (h.path, h.line, h.from_symbol))

    def counts(self) -> dict[str, int]:
        graphs = self._files.values()
        return {
            "files": len(self._files),
            "symbols": sum(len(g.symbols) for g in graphs),
            "references": sum(len(g.references) for g in graphs),
        }

    def reset(self) -> None:
        self._files.clear()


class PostgresGraph:
    """The graph of one repo in Postgres, rewritten file by file as files change."""

    def __init__(self, url: str, repo: str):
        self.url, self.repo = url, repo
        with self._connect() as conn:
            conn.execute(SCHEMA)

    def _connect(self):
        import psycopg

        return psycopg.connect(self.url)

    def sync(self, graphs: list[FileGraph]) -> SyncStats:
        wanted = {g.path: g for g in graphs}
        with self._connect() as conn:
            stored = dict(conn.execute("SELECT path, file_hash FROM code_files WHERE repo = %s", (self.repo,)))
            removed = [path for path in stored if path not in wanted]
            changed = [g for g in graphs if stored.get(g.path) != g.file_hash]
            stale = removed + [g.path for g in changed if g.path in stored]
            with conn.cursor() as cur:
                if stale:
                    for table in ("code_files", "code_symbols", "code_references"):
                        cur.execute(f"DELETE FROM {table} WHERE repo = %s AND path = ANY(%s)", (self.repo, stale))  # noqa: S608 (constant table names)
                cur.executemany(
                    "INSERT INTO code_files VALUES (%s, %s, %s)", [(self.repo, g.path, g.file_hash) for g in changed]
                )
                cur.executemany(
                    "INSERT INTO code_symbols VALUES (%s, %s, %s, %s, %s, %s)",
                    [(self.repo, g.path, s.name, s.kind, s.start, s.end) for g in changed for s in g.symbols],
                )
                cur.executemany(
                    "INSERT INTO code_references VALUES (%s, %s, %s, %s, %s, %s)",
                    [
                        (self.repo, g.path, r.from_symbol, r.target, r.line, r.kind)
                        for g in changed
                        for r in g.references
                    ],
                )
        return SyncStats(len(changed), len(removed))

    def find_symbols(self, name: str) -> list[SymbolHit]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT path, name, kind, start_line, end_line FROM code_symbols"
                " WHERE repo = %s AND (name = %s OR right(name, length(%s) + 1) = '.' || %s)"
                " ORDER BY path, start_line, name",
                (self.repo, name, name, name),
            ).fetchall()
        return [SymbolHit(*row) for row in rows]

    def references(self, name: str, kind: str | None = None) -> list[RefHit]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT path, line, from_symbol, target, kind FROM code_references"
                " WHERE repo = %s AND target = %s AND (%s::text IS NULL OR kind = %s)"
                " ORDER BY path, line, from_symbol",
                (self.repo, short_name(name), kind, kind),
            ).fetchall()
        return [RefHit(*row) for row in rows]

    def callers(self, name: str) -> list[RefHit]:
        return self.references(name, "call")

    def all_symbols(self) -> list[SymbolHit]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT path, name, kind, start_line, end_line FROM code_symbols WHERE repo = %s"
                " ORDER BY path, start_line, name",
                (self.repo,),
            ).fetchall()
        return [SymbolHit(*row) for row in rows]

    def all_references(self) -> list[RefHit]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT path, line, from_symbol, target, kind FROM code_references WHERE repo = %s"
                " ORDER BY path, line, from_symbol",
                (self.repo,),
            ).fetchall()
        return [RefHit(*row) for row in rows]

    def counts(self) -> dict[str, int]:
        with self._connect() as conn:
            return {
                label: conn.execute(f"SELECT count(*) FROM {table} WHERE repo = %s", (self.repo,)).fetchone()[0]  # noqa: S608
                for label, table in (
                    ("files", "code_files"),
                    ("symbols", "code_symbols"),
                    ("references", "code_references"),
                )
            }

    def reset(self) -> None:
        with self._connect() as conn:
            for table in ("code_files", "code_symbols", "code_references"):
                conn.execute(f"DELETE FROM {table} WHERE repo = %s", (self.repo,))  # noqa: S608


def open_graph(settings, repo: str) -> MemoryGraph | PostgresGraph:
    if settings.database_url:
        return PostgresGraph(settings.database_url, repo)
    return MemoryGraph()
