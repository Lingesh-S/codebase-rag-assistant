# tests/test_deploy.py
#
# Checks the Compose deploy files without Docker: every service is built or pinned, waits for what it needs,
# reports its health, keeps its data in a named volume and is reachable from this machine only.

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SERVICES = {"web", "api", "worker", "qdrant", "redis", "postgres"}


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))


def env_of(service: dict) -> dict:
    env = service.get("environment", {})
    return env if isinstance(env, dict) else dict(item.split("=", 1) for item in env)


def test_every_service_is_there(compose):
    assert set(compose["services"]) == SERVICES


def test_every_service_has_a_health_check(compose):
    for name, service in compose["services"].items():
        assert service.get("healthcheck", {}).get("test"), f"{name} has no health check"


def test_images_are_pinned_or_built_from_this_repo(compose):
    for name, service in compose["services"].items():
        if "build" in service:
            build = service["build"]
            dockerfile = ROOT / build["context"] / build.get("dockerfile", "Dockerfile")
            assert dockerfile.is_file(), f"{name}: missing {dockerfile}"
        else:
            assert re.search(r":[\w.-]*\d", service["image"]), f"{name}: image tag is not pinned"
            assert not service["image"].endswith(":latest")


def test_api_and_worker_run_the_python_image_targets(compose):
    services = compose["services"]
    assert services["api"]["build"]["target"] == "api"
    assert services["worker"]["build"]["target"] == "worker"
    dockerfile = (ROOT / services["api"]["build"]["context"] / services["api"]["build"]["dockerfile"]).read_text()
    assert re.search(r"^FROM .+ AS api$", dockerfile, re.M)
    assert re.search(r"^FROM .+ AS worker$", dockerfile, re.M)


def test_api_and_worker_share_the_stores(compose):
    services = compose["services"]
    api, worker = env_of(services["api"]), env_of(services["worker"])
    for env in (api, worker):
        assert env["RAG_VECTOR_STORE"] == "qdrant"
        assert env["QDRANT_URL"] == "http://qdrant:6333"
        assert env["REDIS_URL"] == "redis://redis:6379"
        assert "@postgres:5432/" in env["RAG_DATABASE_URL"]
    # The worker indexes into the same repo cache and sees the same folders the API reads files from.
    assert set(services["api"]["volumes"]) == set(services["worker"]["volumes"])
    assert api["RAG_REPO_CACHE"] == worker["RAG_REPO_CACHE"]
    assert api["RAG_ALLOWED_ROOT"] == worker["RAG_ALLOWED_ROOT"]


def test_services_wait_for_healthy_dependencies(compose):
    services = compose["services"]
    expected = {"api": {"qdrant", "redis", "postgres"}, "worker": {"qdrant", "redis", "postgres"}, "web": {"api"}}
    for name, needs in expected.items():
        depends = services[name]["depends_on"]
        assert set(depends) == needs
        assert all(depends[n]["condition"] == "service_healthy" for n in needs)
    assert env_of(services["web"])["RAG_API_URL"] == "http://api:8000"


def test_only_web_and_api_are_published_and_only_on_localhost(compose):
    for name, service in compose["services"].items():
        ports = service.get("ports", [])
        if name not in {"web", "api"}:
            assert not ports, f"{name} should stay on the compose network"
        for port in ports:
            assert str(port).startswith("127.0.0.1:"), f"{name} publishes {port} beyond this machine"


def test_data_lives_in_declared_named_volumes(compose):
    declared = set(compose["volumes"])
    for name in ("qdrant", "redis", "postgres", "api", "worker"):
        named = {v.split(":")[0] for v in compose["services"][name]["volumes"] if not v.startswith((".", "/", "$"))}
        assert named, f"{name} keeps no data in a named volume"
        assert named <= declared


@pytest.mark.parametrize("ignore_file", [".dockerignore", "web/.dockerignore"])
def test_secrets_and_local_state_stay_out_of_images(ignore_file):
    lines = set((ROOT / ignore_file).read_text(encoding="utf-8").split())
    for entry in (".env", "node_modules"):
        assert any(line.strip("/*").startswith(entry) for line in lines), f"{ignore_file} lets {entry} in"
    if ignore_file == ".dockerignore":
        assert {"venv", "chroma_db", ".repos", "*.pdf", "web"} <= {line.strip("/") for line in lines}


def test_web_builds_a_standalone_server():
    assert re.search(r"output:\s*\"standalone\"", (ROOT / "web/next.config.ts").read_text(encoding="utf-8"))


def test_the_sign_in_callback_can_move_to_a_public_address(compose):
    callback = env_of(compose["services"]["api"])["GITHUB_REDIRECT_URI"]
    assert callback.startswith("${GITHUB_REDIRECT_URI:-http://127.0.0.1:")
