# api/github_auth.py
#
# GitHub sign-in (the OAuth web flow) and the few GitHub API calls the service needs. It is on only
# when GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET are set. The user's token stays in this process's
# memory (see api/sessions.py): it is never written to disk, logged or sent back to the browser.

import os
from dataclasses import dataclass, field
from urllib.parse import urlencode

import httpx

DEFAULT_REDIRECT_URI = "http://127.0.0.1:3000/api/auth/github/callback"  # the Next.js app's proxy
TIMEOUT_SECONDS = 15


class GitHubError(Exception):
    """GitHub refused a code or a token, or could not be reached."""


@dataclass(frozen=True)
class GitHubApp:
    client_id: str
    client_secret: str = field(repr=False)
    redirect_uri: str = DEFAULT_REDIRECT_URI
    oauth_url: str = "https://github.com"
    api_url: str = "https://api.github.com"
    # OAuth apps have no read-only scope for private repositories, so cloning one needs "repo".
    scope: str = "repo read:user"

    @classmethod
    def from_env(cls) -> "GitHubApp | None":
        client_id, secret = os.getenv("GITHUB_CLIENT_ID"), os.getenv("GITHUB_CLIENT_SECRET")
        if not (client_id and secret):
            return None
        return cls(
            client_id,
            secret,
            os.getenv("GITHUB_REDIRECT_URI") or DEFAULT_REDIRECT_URI,
            os.getenv("GITHUB_OAUTH_URL", "https://github.com").rstrip("/"),
            os.getenv("GITHUB_API_URL", "https://api.github.com").rstrip("/"),
        )

    @property
    def secure_cookies(self) -> bool:
        return self.redirect_uri.startswith("https://")


@dataclass(frozen=True)
class GitHubUser:
    login: str
    name: str | None
    avatar_url: str


class GitHubClient:
    def __init__(self, app: GitHubApp, http: httpx.Client | None = None):
        self.app = app
        self.http = http or httpx.Client(timeout=TIMEOUT_SECONDS)

    def authorize_url(self, state: str) -> str:
        query = {
            "client_id": self.app.client_id,
            "redirect_uri": self.app.redirect_uri,
            "scope": self.app.scope,
            "state": state,
            "allow_signup": "false",
        }
        return f"{self.app.oauth_url}/login/oauth/authorize?{urlencode(query)}"

    def exchange(self, code: str) -> str:
        """Trades the code GitHub sent back to the callback for the user's access token."""
        try:
            response = self.http.post(
                f"{self.app.oauth_url}/login/oauth/access_token",
                data={
                    "client_id": self.app.client_id,
                    "client_secret": self.app.client_secret,
                    "code": code,
                    "redirect_uri": self.app.redirect_uri,
                },
                headers={"accept": "application/json"},
            )
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise GitHubError(f"GitHub sign-in failed: {type(exc).__name__}") from exc
        token = body.get("access_token")
        if not token:
            raise GitHubError(f"GitHub sign-in failed: {body.get('error', 'no token returned')}")
        return token

    def _get(self, token: str, path: str) -> httpx.Response:
        try:
            return self.http.get(
                f"{self.app.api_url}{path}",
                headers={
                    "authorization": f"Bearer {token}",
                    "accept": "application/vnd.github+json",
                    "x-github-api-version": "2022-11-28",
                },
            )
        except httpx.HTTPError as exc:
            raise GitHubError(f"Cannot reach GitHub: {type(exc).__name__}") from exc

    def user(self, token: str) -> GitHubUser:
        response = self._get(token, "/user")
        if response.status_code != 200:
            raise GitHubError(f"GitHub did not accept the token (HTTP {response.status_code})")
        body = response.json()
        return GitHubUser(body["login"], body.get("name"), body.get("avatar_url") or "")

    def repo_is_private(self, token: str, owner: str, repo: str) -> bool | None:
        """Whether the repo is private, or None when this user cannot see it at all."""
        response = self._get(token, f"/repos/{owner}/{repo}")
        if response.status_code in (403, 404):
            return None
        if response.status_code != 200:
            raise GitHubError(f"GitHub could not look up {owner}/{repo} (HTTP {response.status_code})")
        return bool(response.json().get("private"))
