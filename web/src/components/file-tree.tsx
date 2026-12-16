// web/src/components/file-tree.tsx
"use client";

import { ChevronRight } from "lucide-react";
import { useMemo, useState } from "react";
import { buildTree, type TreeNode } from "@/lib/tree";

type Props = { paths: string[]; current: string | null; onOpen: (path: string) => void };

export function FileTree({ paths, current, onOpen }: Props) {
  const tree = useMemo(() => buildTree(paths), [paths]);
  // Folders the user has opened or closed by hand; the rest follow the open file.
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
              <span className="w-3.5 shrink-0" />
              <span className="truncate">{node.name}</span>
            </button>
          </li>
        );
      }
      const open = toggled[node.path] ?? ((depth === 0 && !node.name.startsWith(".")) || Boolean(current?.startsWith(`${node.path}/`)));
      return (
        <li key={node.path}>
          <button
            type="button"
            className="tree-row font-medium"
            style={indent}
            aria-expanded={open}
            onClick={() => setToggled({ ...toggled, [node.path]: !open })}
          >
            <ChevronRight aria-hidden className={`size-3.5 shrink-0 transition-transform ${open ? "rotate-90" : ""}`} />
            <span className="truncate">{node.name}</span>
          </button>
          {open ? <ul>{rows(node.children, depth + 1)}</ul> : null}
        </li>
      );
    });

  return (
    <nav aria-label="Files" className="h-full overflow-auto px-2 py-2">
      <ul>{rows(tree, 0)}</ul>
    </nav>
  );
}
