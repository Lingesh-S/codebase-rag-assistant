# tests/test_readme.py
#
# The README shows the state of the CI workflow on main and links to its runs.

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = "https://github.com/Lingesh-S/codebase-rag-assistant/actions/workflows/ci.yml"


def test_readme_shows_the_ci_badge():
    head = "\n".join((ROOT / "README.md").read_text(encoding="utf-8").splitlines()[:5])
    assert f"[![CI]({WORKFLOW}/badge.svg?branch=main)]({WORKFLOW})" in head
    # The badge follows the workflow's file name and stays empty unless it runs on main.
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    assert "main" in workflow[True]["push"]["branches"]  # YAML reads the key "on" as True
