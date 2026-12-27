import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Answer } from "@/components/answer";
import { CodeViewer } from "@/components/code-viewer";
import { FileTree } from "@/components/file-tree";
import { languageColor } from "@/lib/languages";

// The real highlighter needs a browser or Node, not jsdom; highlight.test.ts covers it.
vi.mock("@/lib/highlight", () => ({
  highlight: async (code: string) => code.split("\n").map((text) => [{ text }]),
}));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const source = { n: 1, source: "pkg/auth.py", start_line: 2, end_line: 3, symbol: "hash_password", language: "python", code: "" };

describe("Answer", () => {
  it("opens the cited lines when a citation is clicked", () => {
    const open = vi.fn();
    render(<Answer text="It uses PBKDF2 [1]." sources={[source]} onCite={open} />);
    fireEvent.click(screen.getByRole("button", { name: "Source 1: pkg/auth.py lines 2 to 3" }));
    expect(open).toHaveBeenCalledWith(source);
  });
});

describe("CodeViewer", () => {
  it("marks exactly the cited lines", async () => {
    Element.prototype.scrollIntoView = vi.fn();
    vi.stubGlobal("fetch", async () =>
      Response.json({ path: "pkg/auth.py", language: "python", content: "a = 1\nb = 2\nc = 3\nd = 4\n" }),
    );
    const { container } = render(<CodeViewer repoId="r" target={{ path: "pkg/auth.py", start: 2, end: 3, key: 1 }} />);
    await waitFor(() => expect(container.querySelectorAll("[data-line]")).toHaveLength(4));
    const cited = [...container.querySelectorAll("[data-cited]")].map((line) => line.getAttribute("data-line"));
    expect(cited).toEqual(["2", "3"]);
    await waitFor(() => expect(Element.prototype.scrollIntoView).toHaveBeenCalled());
  });

  it("names the source it shows and numbers its first cited line", async () => {
    Element.prototype.scrollIntoView = vi.fn();
    const content = Array.from({ length: 40 }, (_, i) => `line ${i + 1}`).join("\n");
    vi.stubGlobal("fetch", async () => Response.json({ path: "pkg/auth.py", language: "python", content }));
    const { container } = render(
      <CodeViewer repoId="r" target={{ path: "pkg/auth.py", start: 28, end: 32, cite: 2, key: 1 }} />,
    );
    expect(await screen.findByText("Showing source 2 · lines 28–32")).toBeTruthy();
    await waitFor(() => expect(container.querySelector('[data-line="28"]')?.getAttribute("data-cite-mark")).toBe("2"));
    expect(container.querySelector('[data-line="29"]')?.hasAttribute("data-cite-mark")).toBe(false);
  });

  it("keeps a very long path on one line with the whole path as a tooltip", async () => {
    const path = `${"folder/".repeat(30)}file.py`;
    vi.stubGlobal("fetch", async () => Response.json({ path, language: "python", content: "x = 1" }));
    render(<CodeViewer repoId="r" target={{ path, key: 1 }} />);
    expect((await screen.findByTitle(path)).className).toContain("truncate");
  });
});

describe("FileTree", () => {
  const paths = ["pkg/auth.py", "pkg/cart.py", "README.md"];

  it("narrows the tree to files whose path matches the filter", () => {
    render(<FileTree paths={paths} current={null} onOpen={vi.fn()} />);
    fireEvent.change(screen.getByLabelText("Filter files"), { target: { value: "AUTH" } });
    expect(screen.getByRole("button", { name: "auth.py" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "cart.py" })).toBeNull();
    expect(screen.queryByRole("button", { name: "README.md" })).toBeNull();
    expect(screen.getByRole("button", { name: "pkg" }).getAttribute("aria-expanded")).toBe("true");
  });

  it("says the index has no files rather than that nothing matches", () => {
    render(<FileTree paths={[]} current={null} onOpen={vi.fn()} />);
    expect(screen.getByText("No files in this index")).toBeTruthy();
  });

  it("says so when no file matches", () => {
    render(<FileTree paths={paths} current={null} onOpen={vi.fn()} />);
    fireEvent.change(screen.getByLabelText("Filter files"), { target: { value: "zzz" } });
    expect(screen.getByText("No files match")).toBeTruthy();
  });
});

describe("languageColor", () => {
  it("gives each common language its own colour and others a neutral one", () => {
    expect(languageColor("a/b.py")).not.toBe(languageColor("c.ts"));
    expect(languageColor("c.ts")).toBe(languageColor("c.tsx"));
    expect(languageColor("Makefile")).toBe("var(--faint)");
  });
});
