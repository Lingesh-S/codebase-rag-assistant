import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { IndexProgress } from "@/components/index-progress";
import { StartPage } from "@/components/start-page";
import type { Repo } from "@/lib/api";

vi.mock("@/components/account", () => ({ Account: () => null }));

afterEach(cleanup);

const repos: Repo[] = [
  {
    id: "r1",
    name: "sample_codebase",
    kind: "folder",
    location: "C:\\code\\sample_codebase",
    status: "ready",
    stats: { total_files: 11, total_chunks: 20 },
    job_id: null,
  },
  { id: "r2", name: "broken", kind: "github", location: "https://github.com/a/broken", status: "failed", stats: null, job_id: null },
];

function page(overrides: Partial<Parameters<typeof StartPage>[0]> = {}) {
  const props = {
    repos,
    input: "",
    onInput: vi.fn(),
    onSubmit: vi.fn(),
    onTry: vi.fn(),
    onOpenRepo: vi.fn(),
    progress: null,
    error: null,
    ...overrides,
  };
  render(<StartPage {...props} />);
  return props;
}

describe("StartPage", () => {
  it("shows each recent repository as a card with its index state and size", () => {
    page();
    const ready = screen.getByRole("button", { name: /^sample_codebase, Ready/ });
    expect(within(ready).getByText("11 files · 20 chunks")).toBeTruthy();
    expect(within(ready).getByText("Ready")).toBeTruthy();
    expect(within(ready).getByText("C:\\code\\sample_codebase")).toBeTruthy();
    const failed = screen.getByRole("button", { name: /^broken, Index failed/ });
    expect(within(failed).getByText("Index failed")).toBeTruthy();
    expect(within(failed).getByText("GitHub")).toBeTruthy();
  });

  it("opens a recent repository when its card is clicked", () => {
    const props = page();
    fireEvent.click(screen.getByRole("button", { name: /^sample_codebase, Ready/ }));
    expect(props.onOpenRepo).toHaveBeenCalledWith(repos[0]);
  });

  it("opens an example with one click", () => {
    const props = page();
    fireEvent.click(screen.getByRole("button", { name: "pallets/itsdangerous" }));
    expect(props.onTry).toHaveBeenCalledWith("https://github.com/pallets/itsdangerous");
  });

  it("offers the server's own folder when only that one can be indexed", () => {
    const props = page({ repos: [], folder: "/workspace" });
    expect(screen.queryByRole("button", { name: "sample_codebase" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "/workspace" }));
    expect(props.onTry).toHaveBeenCalledWith("/workspace");
  });

  it("submits what was typed", () => {
    const props = page({ input: "C:\\code\\shop" });
    fireEvent.click(screen.getByRole("button", { name: "Open repository" }));
    expect(props.onSubmit).toHaveBeenCalled();
  });
});

describe("IndexProgress", () => {
  it("marks earlier stages done and counts the current one", () => {
    render(<IndexProgress name="itsdangerous" job={{ id: "j", status: "running", stage: "Embedding", done: 40, total: 132, error: null }} />);
    const state = (label: string) => screen.getByText(label).closest("li")?.getAttribute("data-state");
    expect(state("Reading")).toBe("done");
    expect(state("Splitting")).toBe("done");
    expect(state("Embedding")).toBe("current");
    expect(state("Keyword index")).toBe("todo");
    expect(screen.getByText("40 of 132")).toBeTruthy();
  });

  it("matches a cloning stage that names the repository", () => {
    render(<IndexProgress name="a/b" job={{ id: "j", status: "running", stage: "Cloning a/b", done: 0, total: 0, error: null }} />);
    expect(screen.getByText("Cloning").closest("li")?.getAttribute("data-state")).toBe("current");
  });
});
