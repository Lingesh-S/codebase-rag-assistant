import { describe, expect, it } from "vitest";
import { linkCitations } from "@/lib/citations";
import { buildTree } from "@/lib/tree";

describe("linkCitations", () => {
  it("turns citations into links", () => {
    expect(linkCitations("Hashes [1][2].", 2)).toBe("Hashes [1](#cite-1)[2](#cite-2).");
  });

  it("leaves code and unknown numbers alone", () => {
    const text = "`a[1]` and\n```py\nx[2]\n```\nsee [9]";
    expect(linkCitations(text, 2)).toBe(text);
  });
});

describe("buildTree", () => {
  it("nests folders first, then files, by name", () => {
    const tree = buildTree(["b.py", "pkg/z.py", "pkg/sub/a.py", "a.py"]);
    expect(tree.map((node) => node.name)).toEqual(["pkg", "a.py", "b.py"]);
    expect(tree[0].children?.map((node) => node.path)).toEqual(["pkg/sub", "pkg/z.py"]);
  });
});
