// web/src/lib/tree.ts

export type TreeNode = { name: string; path: string; children?: TreeNode[] };

export function buildTree(paths: string[]): TreeNode[] {
  const root: TreeNode[] = [];
  const folders = new Map<string, TreeNode[]>([["", root]]);
  for (const path of paths) {
    const parts = path.split("/");
    let parent = "";
    parts.forEach((name, i) => {
      const here = parent ? `${parent}/${name}` : name;
      if (i === parts.length - 1) {
        folders.get(parent)!.push({ name, path: here });
      } else if (!folders.has(here)) {
        const children: TreeNode[] = [];
        folders.set(here, children);
        folders.get(parent)!.push({ name, path: here, children });
      }
      parent = here;
    });
  }
  for (const nodes of folders.values()) {
    nodes.sort((a, b) => Number(!a.children) - Number(!b.children) || a.name.localeCompare(b.name));
  }
  return root;
}
