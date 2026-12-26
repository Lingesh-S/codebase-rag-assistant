# api/sessions.py
#
# Signed-in sessions and pending sign-ins, in memory. The browser holds only a random session id in an
# HttpOnly cookie; the GitHub token stays here, so a restart signs everyone out and leaves no token behind.

import secrets
import threading
import time
from dataclasses import dataclass, field

from api.github_auth import GitHubUser

SESSION_SECONDS = 8 * 3600
STATE_SECONDS = 10 * 60
COOKIE = "rag_session"


@dataclass
class Session:
    id: str
    user: GitHubUser
    token: str = field(repr=False)
    expires_at: float = 0.0


class SessionStore:
    def __init__(self, session_seconds: int = SESSION_SECONDS, clock=time.monotonic):
        self.session_seconds = session_seconds
        self.clock = clock
        self._sessions: dict[str, Session] = {}
        self._states: dict[str, tuple[str, float]] = {}  # state -> (path to return to, expiry)
        self._lock = threading.Lock()

    def new_state(self, next_path: str) -> str:
        state = secrets.token_urlsafe(32)
        with self._lock:
            now = self.clock()
            self._states = {k: v for k, v in self._states.items() if v[1] > now}
            self._states[state] = (next_path, now + STATE_SECONDS)
        return state

    def take_state(self, state: str) -> str | None:
        """The path to return to, once per state; None for a state this server never issued or that expired."""
        with self._lock:
            entry = self._states.pop(state, None)
        if entry is None or entry[1] < self.clock():
            return None
        return entry[0]

    def create(self, user: GitHubUser, token: str) -> Session:
        session = Session(secrets.token_urlsafe(32), user, token, self.clock() + self.session_seconds)
        with self._lock:
            self._sessions[session.id] = session
        return session

    def get(self, session_id: str | None) -> Session | None:
        if not session_id:
            return None
        session = self._sessions.get(session_id)
        if session and session.expires_at < self.clock():
            self.delete(session_id)
            return None
        return session

    def delete(self, session_id: str | None) -> None:
        with self._lock:
            self._sessions.pop(session_id or "", None)
