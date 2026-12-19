# utils/graph.py
#
# Definitions and references of one source file: the rows of the code graph. Python is read with `ast`,
# the other languages with tree-sitter (the same parse the chunker uses for symbols).

import ast
import hashlib
import re
from dataclasses import dataclass, field

from utils.symbols import Symbol, _parser, extract_symbols, grammar_for

# Tree-sitter node types that call something, and the field holding the callee (None = first named child).
CALLS = {
    "javascript": {"call_expression": "function", "new_expression": "constructor"},
    "typescript": {"call_expression": "function", "new_expression": "constructor"},
    "java": {"method_invocation": "name", "object_creation_expression": "type"},
    "kotlin": {"call_expression": None},
    "go": {"call_expression": "function"},
    "rust": {"call_expression": "function", "macro_invocation": "macro"},
    "ruby": {"call": "method"},
    "php": {
        "function_call_expression": "function",
        "member_call_expression": "name",
        "scoped_call_expression": "name",
        "object_creation_expression": None,
    },
    "csharp": {"invocation_expression": "function", "object_creation_expression": "type"},
    "c": {"call_expression": "function"},
    "cpp": {"call_expression": "function"},
}
CALLS["tsx"] = CALLS["typescript"]

IMPORTS = {
    "import_statement",  # JavaScript, TypeScript
    "import_declaration",  # Java, Go
    "import_header",  # Kotlin
    "use_declaration",  # Rust
    "namespace_use_declaration",  # PHP
    "preproc_include",  # C, C++
    "using_directive",  # C#
}
STRINGS = {"string", "string_literal", "interpreted_string_literal", "raw_string_literal", "system_lib_string"}
REQUIRES = {"require", "require_relative", "load"}  # Ruby imports are calls

IDENTIFIER = re.compile(r"[A-Za-z_$][\w$]*")
GENERICS = re.compile(r"<[^<>]*>")


@dataclass
class SymbolRow:
    name: str  # qualified: Class.method
    kind: str
    start: int  # 1-based, inclusive
    end: int


@dataclass
class RefRow:
    from_symbol: str  # qualified name of the enclosing definition, "" at module level
    target: str  # the name that is called, imported or referenced (last part of a dotted name)
    line: int
    kind: str  # call, import or reference


@dataclass
class FileGraph:
    path: str
    file_hash: str
    symbols: list[SymbolRow] = field(default_factory=list)
    references: list[RefRow] = field(default_factory=list)


def extract_graph(path: str, text: str, language: str) -> FileGraph:
    """The definitions and references in one file; empty for unsupported languages and unparsable files."""
    graph = FileGraph(path, hashlib.sha256(text.encode("utf-8")).hexdigest())
    suffix = "." + path.rsplit(".", 1)[-1] if "." in path else ""
    if language == "python":
        _python_graph(text, graph)
    else:
        _tree_sitter_graph(text, language, suffix, graph)
    return graph


# --- Python ---


def _python_graph(text: str, graph: FileGraph) -> None:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return
    _py_visit(tree, "", False, graph)


def _py_visit(node: ast.AST, scope: str, in_class: bool, graph: FileGraph) -> None:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            name = f"{scope}.{child.name}" if scope else child.name
            if isinstance(child, ast.ClassDef):
                kind = "class"
                for base in child.bases:
                    _py_reference(base, scope, graph)
            else:
                kind = "method" if in_class else "function"
            graph.symbols.append(SymbolRow(name, kind, child.lineno, child.end_lineno or child.lineno))
            for decorator in child.decorator_list:
                _py_reference(decorator, name, graph)
            _py_visit(child, name, isinstance(child, ast.ClassDef), graph)
            continue
        _py_references(child, scope, graph)
        _py_visit(child, scope, in_class, graph)


def _py_references(node: ast.AST, scope: str, graph: FileGraph) -> None:
    """The references a single node makes: imports, calls, and exception classes raised or caught."""
    if isinstance(node, ast.Import):
        graph.references += [RefRow(scope, a.name, node.lineno, "import") for a in node.names]
    elif isinstance(node, ast.ImportFrom):
        graph.references += [RefRow(scope, a.name, node.lineno, "import") for a in node.names if a.name != "*"]
    elif isinstance(node, ast.Call):
        target = _py_name(node.func)
        if target:
            graph.references.append(RefRow(scope, target, node.func.end_lineno or node.lineno, "call"))
    elif isinstance(node, ast.Raise) and node.exc is not None:
        _py_reference(node.exc, scope, graph, classes_only=True)
    elif isinstance(node, ast.ExceptHandler) and node.type is not None:
        for exc in node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]:
            _py_reference(exc, scope, graph, classes_only=True)


def _py_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _py_reference(node: ast.AST, scope: str, graph: FileGraph, classes_only: bool = False) -> None:
    """A class used as a base, decorator or exception (calls are recorded as calls instead)."""
    if isinstance(node, ast.Call):
        return
    target = _py_name(node)
    if target and not (classes_only and target[0].islower()):  # `raise exc` names a variable, not a class
        graph.references.append(RefRow(scope, target, node.end_lineno or node.lineno, "reference"))


# --- tree-sitter languages ---


def _tree_sitter_graph(text: str, language: str, suffix: str, graph: FileGraph) -> None:
    grammar = grammar_for(language, suffix)
    symbols = extract_symbols(text, language, suffix) if grammar else None
    parser = _parser(grammar) if grammar else None
    if symbols is None or parser is None:
        return
    flat: list[tuple[int, int, str]] = []
    _flatten(symbols, "", graph, flat)
    root = parser.parse(text.encode("utf-8")).root_node
    calls = CALLS[grammar]
    stack = [root]
    while stack:
        node = stack.pop()
        stack.extend(reversed(node.named_children))
        if node.type in IMPORTS:
            for target in _import_targets(node):
                graph.references.append(
                    RefRow(_enclosing(flat, node.start_point[0] + 1), target, node.start_point[0] + 1, "import")
                )
        elif node.type in calls:
            callee = node.child_by_field_name(calls[node.type]) if calls[node.type] else _first(node)
            target = _callee_name(callee)
            line = (callee.end_point[0] if callee is not None else node.start_point[0]) + 1
            if grammar == "ruby" and target in REQUIRES:
                module = _strings(node)
                if module:
                    graph.references.append(RefRow(_enclosing(flat, line), module[0], line, "import"))
            elif target:
                graph.references.append(RefRow(_enclosing(flat, line), target, line, "call"))
    graph.references.sort(key=lambda r: r.line)


def _flatten(symbols: list[Symbol], parent: str, graph: FileGraph, flat: list[tuple[int, int, str]]) -> None:
    for symbol in symbols:
        name = f"{parent}.{symbol.name}" if parent and symbol.name else symbol.name or parent
        if not name:
            continue
        graph.symbols.append(SymbolRow(name, symbol.kind, symbol.start, symbol.end))
        flat.append((symbol.start, symbol.end, name))
        _flatten(symbol.children, name, graph, flat)


def _enclosing(flat: list[tuple[int, int, str]], line: int) -> str:
    """The innermost definition that contains the line: the shortest range wins."""
    inside = [(end - start, name) for start, end, name in flat if start <= line <= end]
    return min(inside)[1] if inside else ""


def _first(node):
    return node.named_children[0] if node.named_children else None


def _callee_name(node) -> str:
    """The last plain name of a callee: `a.b.c` and `a::b` give c and b; `f(x)(y)` has no name."""
    if node is None:
        return ""
    text = node.text.decode("utf-8", errors="replace")
    while (stripped := GENERICS.sub("", text)) != text:
        text = stripped
    text = text.rstrip().rstrip("!")
    if text.endswith((")", "]")):
        return ""
    names = IDENTIFIER.findall(text)
    return names[-1] if names else ""


def _strings(node) -> list[str]:
    """Text of the string literals under a node, without quotes; does not look inside a string."""
    found, stack = [], [node]
    while stack:
        current = stack.pop()
        if current.type in STRINGS:
            found.append(current.text.decode("utf-8", errors="replace").strip("\"'`<>"))
        else:
            stack.extend(reversed(current.named_children))
    return found


def _import_targets(node) -> list[str]:
    strings = _strings(node)
    if strings:
        return strings
    text = node.text.decode("utf-8", errors="replace").strip().rstrip(";")
    text = re.sub(r"^(import|use|using|static)\s+(static\s+)?", "", text)
    return [text] if text else []
