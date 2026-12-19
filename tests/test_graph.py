import pytest

from utils.graph import extract_graph

PYTHON = """
import os
from pkg.mod import helper, other as alias


class Base:
    pass


class Cart(Base):
    def total(self):
        return helper(self.items)

    def add(self, item):
        self.total()
        self.items.append(item)


def main():
    cart = Cart()
    cart.add(1)
    helper(2)
"""


def names(graph):
    return [(s.name, s.kind) for s in graph.symbols]


def refs(graph, kind):
    return sorted((r.from_symbol, r.target, r.line) for r in graph.references if r.kind == kind)


def test_python_symbols_are_qualified_with_exact_lines():
    graph = extract_graph("shop.py", PYTHON, "python")
    assert names(graph) == [
        ("Base", "class"),
        ("Cart", "class"),
        ("Cart.total", "method"),
        ("Cart.add", "method"),
        ("main", "function"),
    ]
    total = next(s for s in graph.symbols if s.name == "Cart.total")
    assert (total.start, total.end) == (11, 12)


def test_python_calls_name_the_enclosing_symbol():
    graph = extract_graph("shop.py", PYTHON, "python")
    assert refs(graph, "call") == [
        ("Cart.add", "append", 16),
        ("Cart.add", "total", 15),
        ("Cart.total", "helper", 12),
        ("main", "Cart", 20),
        ("main", "add", 21),
        ("main", "helper", 22),
    ]


def test_python_imports_and_inheritance():
    graph = extract_graph("shop.py", PYTHON, "python")
    assert refs(graph, "import") == [("", "helper", 3), ("", "os", 2), ("", "other", 3)]
    assert refs(graph, "reference") == [("", "Base", 10)]


def test_python_decorators_and_module_level_calls():
    text = "import functools\n\n\n@functools.cache\ndef f():\n    return 1\n\n\nf()\n"
    graph = extract_graph("m.py", text, "python")
    assert refs(graph, "reference") == [("f", "cache", 4)]
    assert refs(graph, "call") == [("", "f", 9)]


def test_python_syntax_error_gives_an_empty_graph():
    graph = extract_graph("broken.py", "def f(:\n", "python")
    assert graph.symbols == [] and graph.references == []
    assert graph.file_hash


def test_javascript_calls_imports_and_methods():
    text = (
        'import { fetchData } from "./api";\n'
        "export function load(url) {\n  return fetchData(url);\n}\n"
        "class Store {\n  save(x) {\n    this.write(x);\n  }\n  write(x) {\n    console.log(x);\n  }\n}\n"
    )
    graph = extract_graph("store.js", text, "js")
    assert refs(graph, "import") == [("", "./api", 1)]
    assert refs(graph, "call") == [("Store.save", "write", 7), ("Store.write", "log", 10), ("load", "fetchData", 3)]


CALLS = {
    "js": ("a.js", "function a() { b(); }\nfunction b() {}\n"),
    "ts": ("a.ts", "function a(): void { b(); }\nfunction b(): void {}\n"),
    "tsx": ("a.tsx", "function a() { b(); return null; }\nfunction b() {}\n"),
    "java": ("A.java", "class A {\n  void a() { b(); }\n  void b() {}\n}\n"),
    "kotlin": ("a.kt", "fun a() { b() }\nfun b() {}\n"),
    "go": ("a.go", "package main\nfunc a() { b() }\nfunc b() {}\n"),
    "rust": ("a.rs", "fn a() { b(); }\nfn b() {}\n"),
    "ruby": ("a.rb", "def a\n  b()\nend\n\ndef b\nend\n"),
    "php": ("a.php", "<?php\nfunction a() { b(); }\nfunction b() {}\n"),
    "csharp": ("A.cs", "class A {\n  void a() { b(); }\n  void b() {}\n}\n"),
    "c": ("a.c", "void b(void) {}\nvoid a(void) { b(); }\n"),
    "cpp": ("a.cpp", "void b() {}\nvoid a() { b(); }\n"),
}


@pytest.mark.parametrize("language", CALLS)
def test_every_language_finds_the_call_from_a_to_b(language):
    path, text = CALLS[language]
    graph = extract_graph(path, text, "ts" if language == "tsx" else language)
    callers = {(r.from_symbol.split(".")[-1], r.target) for r in graph.references if r.kind == "call"}
    assert ("a", "b") in callers


def test_method_receivers_and_scopes_resolve_to_the_last_name():
    text = "package main\nfunc a() {\n  s.repo.Save(x)\n  fmt.Println(x)\n}\n"
    graph = extract_graph("a.go", text, "go")
    assert {r.target for r in graph.references if r.kind == "call"} == {"Save", "Println"}
    rust = extract_graph("a.rs", "fn a() { Vec::new(); x.y.len(); }\n", "rust")
    assert {r.target for r in rust.references if r.kind == "call"} == {"new", "len"}


def test_includes_and_requires_are_imports():
    c = extract_graph("a.c", '#include <stdio.h>\n#include "util.h"\nint main(void) { return 0; }\n', "c")
    assert refs(c, "import") == [("", "stdio.h", 1), ("", "util.h", 2)]
    ruby = extract_graph("a.rb", "require 'json'\nrequire_relative 'util'\n", "ruby")
    assert refs(ruby, "import") == [("", "json", 1), ("", "util", 2)]


def test_unsupported_language_has_no_graph_but_keeps_the_hash():
    graph = extract_graph("notes.md", "# title\n", "markdown")
    assert graph.symbols == [] and graph.references == []
    assert len(graph.file_hash) == 64
