# rag_pipeline/wiki.py
#
# A generated wiki for a codebase: one Markdown page per module (a source file that defines something) and an
# index. The diagrams come from the code graph (which module uses which), the summaries from the LLM reading the
# module's code, and every definition links to its lines. The pages go into a folder of their own, never into the
# indexed repo.
#
# Usage (from the project root):
#   python -m rag_pipeline.wiki --repo sample_codebase
#   python -m rag_pipeline.wiki --repo https://github.com/pallets/itsdangerous --provider ollama

import argparse
import os
import posixpath
import shutil
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

# Load .env before importing project modules: they read their defaults (models, paths) at import time.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from graph.store import MemoryGraph, RefHit, SymbolHit, short_name  # noqa: E402
from loaders.code_loader import load_codebase  # noqa: E402
from loaders.github import RepoRef, clone_or_update, parse_github_url  # noqa: E402
from rag_pipeline import tracing  # noqa: E402
from rag_pipeline.generator import LLM, PROVIDERS, available_providers, get_llm, stream_reply  # noqa: E402
from rag_pipeline.pipeline import PROJECT_ROOT  # noqa: E402
from utils.graph import extract_graph  # noqa: E402

MAX_CODE_CHARS = 6000  # how much of a module the model reads
MAX_AMBIGUOUS_FILES = 3  # a name defined in more files than this (load, get, run) says nothing about who uses whom
MAX_DIAGRAM_NEIGHBOURS = 8
MAX_OVERVIEW_EDGES = 40
MAX_OVERVIEW_NODES = 30  # above this the overview draws folders instead of files
MAX_DEFINITIONS = 60
MAX_CALL_SITES = 15

SUMMARY_SYSTEM = (
    "You write one section of a code wiki. In 2 to 4 plain sentences, say what the given module is for and what "
    "its main definitions do. Use only what the code shows. No headings, no bullet lists, no code blocks."
)

Progress = Callable[[str, int, int], None]


@dataclass
class WikiResult:
    folder: Path
    pages: list[str] = field(default_factory=list)  # relative to the folder, index.md first
    failed: list[str] = field(default_factory=list)  # modules whose summary could not be written


def wiki_dir(repo_id: str, repo_cache: str | Path) -> Path:
    """Where a repo's wiki goes: next to the cloned repos, in the folder git ignores."""
    return Path(os.getenv("RAG_WIKI_DIR", str(Path(repo_cache) / "wiki"))) / repo_id


def source_link(root: Path, path: str, start: int, end: int, base_url: str | None) -> str:
    """A link to the lines of a file: GitHub's blob address for a cloned repo, else the file's own address."""
    lines = f"L{start}" if start == end else f"L{start}-L{end}"
    if base_url:
        return f"{base_url}/{quote(path)}#{lines}"
    return f"{(root / path).as_uri()}#{lines}"


def module_edges(symbols: list[SymbolHit], references: list[RefHit]) -> Counter[tuple[str, str]]:
    """
    Which module uses which, counted in references: (user, defining module) -> number of references.

    A reference names a definition by its last part, so a name defined in the user's own file is a local
    call and a name defined in more than a few files is too ambiguous to say anything.
    """
    defined_in: dict[str, set[str]] = {}
    for symbol in symbols:
        defined_in.setdefault(short_name(symbol.name), set()).add(symbol.path)
    return Counter((user, target) for user, target, _ in resolved_references(defined_in, references))


def resolved_references(defined_in: dict[str, set[str]], references: list[RefHit]) -> list[tuple[str, str, RefHit]]:
    resolved = []
    for ref in references:
        files = defined_in.get(ref.target, set())
        if not files or ref.path in files or len(files) > MAX_AMBIGUOUS_FILES:
            continue
        resolved += [(ref.path, target, ref) for target in sorted(files)]
    return resolved


def node_label(text: str) -> str:
    return text.replace('"', "'")


def module_diagram(path: str, uses: Counter, used_by: Counter) -> str:
    """A Mermaid flowchart of one module with what it depends on (right) and what depends on it (left)."""
    lines = ["flowchart LR", f'  m0["{node_label(path)}"]:::here']
    ids = {path: "m0"}

    def node(name: str) -> str:
        if name not in ids:
            ids[name] = f"m{len(ids)}"
            lines.append(f'  {ids[name]}["{node_label(name)}"]')
        return ids[name]

    for name, count in used_by.most_common(MAX_DIAGRAM_NEIGHBOURS):
        lines.append(f"  {node(name)} -->|{count}| m0")
    for name, count in uses.most_common(MAX_DIAGRAM_NEIGHBOURS):
        lines.append(f"  m0 -->|{count}| {node(name)}")
    lines.append("  classDef here fill:#e8f0fe,stroke:#4a6fa5,stroke-width:2px")
    return "\n".join(lines)


def overview_diagram(modules: list[str], edges: Counter[tuple[str, str]]) -> str:
    """The architecture of the whole repo: files as nodes, or their folders when there are many files."""
    group = len(modules) > MAX_OVERVIEW_NODES

    def label(path: str) -> str:
        return (posixpath.dirname(path) or "(root)") if group else path

    weights = Counter()
    for (user, target), count in edges.items():
        if label(user) != label(target):
            weights[(label(user), label(target))] += count
    nodes = sorted({label(m) for m in modules})
    ids = {name: f"n{i}" for i, name in enumerate(nodes)}
    lines = ["flowchart LR"]
    lines += [f'  {ids[name]}["{node_label(name)}"]' for name in nodes]
    for (user, target), count in weights.most_common(MAX_OVERVIEW_EDGES):
        lines.append(f"  {ids[user]} -->|{count}| {ids[target]}")
    return "\n".join(lines)


def read_module(root: Path, path: str) -> str:
    target = (root / path).resolve()
    if not target.is_relative_to(root.resolve()):
        return ""
    return target.read_text(encoding="utf-8", errors="replace")


def summarise(llm: LLM, path: str, symbols: list[SymbolHit], code: str) -> str:
    """The model's short description of a module, written from its code."""
    names = ", ".join(f"{s.name} ({s.kind})" for s in symbols[:40])
    prompt = f"Module {path}\nDefinitions: {names}\n\n```\n{code[:MAX_CODE_CHARS]}\n```"
    text = "".join(
        stream_reply(llm, SUMMARY_SYSTEM, [{"role": "user", "content": prompt}], max_tokens=400, effort="low")
    ).strip()
    if not text:
        raise ValueError("the model returned no text")
    return text


def page_path(module: str) -> str:
    return f"modules/{module}.md"


def relative(target: str, from_page: str) -> str:
    return posixpath.relpath(target, posixpath.dirname(from_page) or ".")


def build_wiki(
    graph: MemoryGraph,
    root: Path,
    out: Path,
    llm: LLM | None,
    source_base: str | None = None,
    progress: Progress | None = None,
) -> WikiResult:
    """Writes the wiki of the codebase at root into out, replacing what an earlier run wrote there."""
    report = progress or (lambda stage, done, total: None)
    root, out = Path(root).resolve(), Path(out)
    symbols, references = graph.all_symbols(), graph.all_references()
    by_module: dict[str, list[SymbolHit]] = {}
    for symbol in symbols:
        by_module.setdefault(symbol.path, []).append(symbol)

    defined_in: dict[str, set[str]] = {}
    for symbol in symbols:
        defined_in.setdefault(short_name(symbol.name), set()).add(symbol.path)
    resolved = resolved_references(defined_in, references)
    edges = Counter((user, target) for user, target, _ in resolved)
    for user, _ in edges:  # a file that only imports (an __init__.py re-exporting) has no definitions but is a module
        by_module.setdefault(user, [])
    modules = sorted(by_module)
    call_sites: dict[str, list[tuple[str, RefHit]]] = {}
    for user, target, ref in resolved:
        call_sites.setdefault(target, []).append((user, ref))

    shutil.rmtree(out / "modules", ignore_errors=True)
    result = WikiResult(out, ["index.md"])
    summaries = {}
    with tracing.span("wiki", "chain", {"folder": root.name, "modules": len(modules)}):
        for number, module in enumerate(modules, 1):
            report(f"Summarising {module}", number, len(modules))
            summaries[module] = None
            if llm is not None:
                try:
                    summaries[module] = summarise(llm, module, by_module[module], read_module(root, module))
                except Exception:  # one bad reply must not lose the rest of the wiki
                    result.failed.append(module)
    for module in modules:
        uses = Counter({t: c for (u, t), c in edges.items() if u == module})
        used_by = Counter({u: c for (u, t), c in edges.items() if t == module})
        text = module_page(module, by_module[module], summaries[module], uses, used_by, call_sites, root, source_base)
        write_page(out / page_path(module), text)
        result.pages.append(page_path(module))
    report("Writing the index", len(modules), len(modules))
    index = index_page(modules, by_module, summaries, edges, root, source_base)
    write_page(out / "index.md", index)
    return result


def write_page(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def first_sentence(text: str | None) -> str:
    if not text:
        return "No summary."
    return text.split(". ")[0].strip().replace("\n", " ").rstrip(".") + "."


def module_page(  # noqa: PLR0913, PLR0917 (everything a page shows comes from the same graph)
    module: str,
    symbols: list[SymbolHit],
    summary: str | None,
    uses: Counter,
    used_by: Counter,
    call_sites: dict[str, list[tuple[str, RefHit]]],
    root: Path,
    source_base: str | None,
) -> str:
    here = page_path(module)

    def link(path: str, start: int, end: int, label: str | None = None) -> str:
        return f"[{label or f'{path}:{start}'}]({source_link(root, path, start, end, source_base)})"

    lines = [f"# {module}", ""]
    lines += [summary or "No summary: no language model was available when this page was written.", ""]
    last_line = max((s.end for s in symbols), default=len(read_module(root, module).splitlines()) or 1)
    lines += [f"Source: {link(module, 1, last_line, module)}", ""]
    lines += ["## Architecture", "", "```mermaid", module_diagram(module, uses, used_by), "```", ""]
    lines += ["## Definitions", ""]
    if not symbols:
        lines += ["This file defines nothing of its own; it only uses other modules.", ""]
    lines += ["| Name | Kind | Lines |", "|---|---|---|"] if symbols else []
    for symbol in symbols[:MAX_DEFINITIONS]:
        span = link(module, symbol.start, symbol.end, f"{symbol.start}-{symbol.end}")
        lines.append(f"| `{symbol.name}` | {symbol.kind} | {span} |")
    if len(symbols) > MAX_DEFINITIONS:
        lines.append(f"| ... {len(symbols) - MAX_DEFINITIONS} more | | |")
    lines.append("")
    if uses:
        lines += ["## Depends on", ""]
        lines += [f"- [{name}]({relative(page_path(name), here)}) ({count})" for name, count in uses.most_common()]
        lines.append("")
    if used_by:
        lines += ["## Used by", ""]
        lines += [f"- [{name}]({relative(page_path(name), here)}) ({count})" for name, count in used_by.most_common()]
        lines.append("")
        lines += ["### Call sites", ""]
        for user, ref in sorted(call_sites.get(module, []), key=lambda s: (s[0], s[1].line))[:MAX_CALL_SITES]:
            where = f" in `{ref.from_symbol}`" if ref.from_symbol else ""
            lines.append(f"- {link(user, ref.line, ref.line)}{where}: {ref.kind} of `{ref.target}`")
        lines.append("")
    return "\n".join(lines)


def index_page(
    modules: list[str],
    by_module: dict[str, list[SymbolHit]],
    summaries: dict[str, str | None],
    edges: Counter[tuple[str, str]],
    root: Path,
    source_base: str | None,
) -> str:
    lines = [f"# {root.name}", ""]
    lines += [f"{len(modules)} modules, {sum(len(s) for s in by_module.values())} definitions.", ""]
    lines += ["## Architecture", "", "```mermaid", overview_diagram(modules, edges), "```", ""]
    lines += ["## Modules", "", "| Module | What it does |", "|---|---|"]
    for module in modules:
        lines.append(f"| [{module}]({page_path(module)}) | {first_sentence(summaries[module])} |")
    lines.append("")
    return "\n".join(lines)


def github_base(ref: RepoRef) -> str:
    return f"https://github.com/{ref.owner}/{ref.repo}/blob/{quote(ref.ref) if ref.ref else 'HEAD'}"


def graph_of(folder: Path) -> MemoryGraph:
    graph = MemoryGraph()
    documents = load_codebase(folder)
    graph.sync([extract_graph(d.metadata["source"], d.page_content, d.metadata["language"]) for d in documents])
    return graph


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Generate a Markdown wiki with diagrams for a codebase.")
    parser.add_argument("--repo", required=True, help="a folder, or a public GitHub URL (it is cloned into .repos)")
    parser.add_argument("--out", help="where to write the wiki (default: .repos/wiki/<name>)")
    parser.add_argument(
        "--provider", choices=[*PROVIDERS, "none"], help="LLM for the summaries (default: first one configured)"
    )
    parser.add_argument("--model", help="model name for the chosen provider")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    repo_cache = Path(os.getenv("RAG_REPO_CACHE", str(PROJECT_ROOT / ".repos")))
    source_base = None
    if Path(args.repo).is_dir():
        folder = Path(args.repo).resolve()
    else:
        try:
            ref = parse_github_url(args.repo)
        except ValueError:
            print(f"Not a folder or a GitHub URL: {args.repo}", file=sys.stderr)
            return 1
        print(f"Cloning {ref.name} ...")
        folder, source_base = clone_or_update(ref, repo_cache), github_base(ref)
    provider = args.provider or next(iter(available_providers()), "none")
    llm = None if provider == "none" else get_llm(provider, args.model)
    print(f"LLM: {provider} / {llm.model}" if llm else "LLM: none (pages list the code without summaries)")
    out = Path(args.out) if args.out else wiki_dir(folder.name, repo_cache)

    def show(stage: str, done: int, total: int) -> None:
        print(f"[{done}/{total}] {stage}", flush=True)

    result = build_wiki(graph_of(folder), folder, out, llm, source_base, show)
    print(f"Wrote {len(result.pages)} pages to {out}")
    if result.failed:
        print(f"No summary for: {', '.join(result.failed)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
