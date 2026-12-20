// web/src/components/file-tree.tsx
"use client";

import { ChevronRight, Search } from "lucide-react";
import { useMemo, useState } from "react";
import { languageColor } from "@/lib/languages";
import { buildTree, type TreeNode } from "@/lib/tree";

type Props = { paths: string[]; current: string | null; onOpen: (path: string) => void };

export function FileTree({ paths, current, onOpen }: Props) {
  const [query, setQuery] = useState("");
  const needle = query.trim().toLowerCase();
  const shown = useMemo(
    () => (needle ? paths.filter((path) => path.toLowerCase().includes(needle)) : paths),
    [paths, needle],
  );
  const tree = useMemo(() => buildTree(shown), [shown]);
  // Folders the user has opened or closed by hand; the rest follow the open file. A filter opens them all.
  const [toggled, setToggled] = useState<Record<string, boolean>>({});

  const rows = (nodes: TreeNode[], depth: number) =>
    nodes.map((node) => {
      const indent = { paddingLeft: `${depth * 0.875 + 0.5}rem` };
      if (!node.children) {
        return (
          <li key={node.path}>
            <button
              type="button"
              className="tree-row"
              style={indent}
              aria-current={node.path === current || undefined}
              title={node.path}
              onClick={() => onOpen(node.path)}
            >
              <span aria-hidden className="grid w-3.5 shrink-0 place-items-center">
                <span className="size-2 rounded-[3px]" style={{ background: languageColor(node.path) }} />
              </span>
              <span className="truncate">{node.name}</span>
            </button>
          </li>
        );
      }
      const open =
        Boolean(needle) ||
        (toggled[node.path] ?? ((depth === 0 && !node.name.startsWith(".")) || Boolean(current?.startsWith(`${node.path}/`))));
      return (
        <li key={node.path}>
          <button
            type="button"
            className="tree-row text-foreground"
            style={indent}
            aria-expanded={open}
            onClick={() => setToggled({ ...toggled, [node.path]: !open })}
          >
            <ChevronRight aria-hidden className={`size-3.5 shrink-0 text-faint transition-transform ${open ? "rotate-90" : ""}`} />
            <span className="truncate">{node.name}</span>
          </button>
          {open ? <ul>{rows(node.children, depth + 1)}</ul> : null}
        </li>
      );
    });

  return (
    <nav aria-label="Files" className="flex h-full min-h-0 flex-col">
      <label className="mx-2 mt-2 mb-1 flex items-center gap-2 rounded-md border bg-background px-2 py-1 text-xs text-faint focus-within:border-primary">
        <Search aria-hidden className="size-3.5 shrink-0" />
        <input
          aria-label="Filter files"
          placeholder="Filter files"
          className="min-w-0 flex-1 bg-transparent text-foreground outline-none placeholder:text-faint"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
      </label>
      {shown.length ? (
        <ul className="min-h-0 flex-1 overflow-auto px-2 py-1">{rows(tree, 0)}</ul>
      ) : (
        <p className="px-4 py-3 text-sm text-muted-foreground">{paths.length ? "No files match" : "No files in this index"}</p>
      )}
    </nav>
  );
}
