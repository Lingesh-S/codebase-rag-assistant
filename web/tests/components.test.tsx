import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Answer } from "@/components/answer";
import { CodeViewer } from "@/components/code-viewer";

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
});
