import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Workspace } from "@/components/workspace";
import { repoSource } from "@/lib/api";

vi.mock("@/lib/highlight", () => ({
  highlight: async (code: string) => code.split("\n").map((text) => [{ text }]),
}));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("repoSource", () => {
  it("tells a GitHub address from a folder", () => {
    expect(repoSource(" https://github.com/pallets/itsdangerous ")).toEqual({
      github_url: "https://github.com/pallets/itsdangerous",
    });
    expect(repoSource("github.com/a/b")).toEqual({ github_url: "https://github.com/a/b" });
    expect(repoSource('"C:\\code\\github.com-notes"')).toEqual({ path: "C:\\code\\github.com-notes" });
  });
});

const repo = { id: "r1", name: "shop", kind: "folder", location: "/shop", status: "not_indexed", stats: null, job_id: null };
const answer = [
  'event: step\ndata: {"label":"Searching: passwords"}',
  'event: sources\ndata: {"sources":[{"n":1,"source":"pkg/auth.py","start_line":2,"end_line":2,"symbol":"","language":"python","code":""}]}',
  'event: token\ndata: {"text":"PBKDF2 is used [1]."}',
  'event: done\ndata: {"provider":"ollama","model":"m"}',
].join("\n\n");

function fakeApi(chat: string) {
  return vi.fn(async (url: string, init?: RequestInit) => {
    if (url === "/api/repos" && init?.method === "GET") return Response.json([]);
    if (url === "/api/repos") return Response.json(repo);
    if (url === "/api/repos/r1/index") return Response.json({ id: "j1", status: "done", error: null });
    if (url === "/api/repos/r1") return Response.json({ ...repo, status: "ready" });
    if (url === "/api/repos/r1/files") return Response.json([{ path: "pkg/auth.py", language: "python" }]);
    if (url === "/api/repos/r1/chat") return new Response(chat + "\n\n");
    return Response.json({ path: "pkg/auth.py", language: "python", content: "a\nb\nc" });
  });
}

async function openRepo() {
  Element.prototype.scrollIntoView = vi.fn();
  render(<Workspace />);
  fireEvent.change(screen.getByLabelText("Folder path or GitHub URL"), { target: { value: "/shop" } });
  fireEvent.click(screen.getByRole("button", { name: "Open repository" }));
  await screen.findByRole("button", { name: "pkg" });
}

function ask(question: string) {
  fireEvent.change(screen.getByLabelText("Question"), { target: { value: question } });
  fireEvent.click(screen.getByRole("button", { name: "Ask" }));
}

describe("Workspace", () => {
  it("indexes a repo, answers and opens the cited line", async () => {
    vi.stubGlobal("fetch", fakeApi(answer));
    await openRepo();
    ask("How are passwords hashed?");
    fireEvent.click(await screen.findByRole("button", { name: "Source 1: pkg/auth.py lines 2 to 2" }));
    await waitFor(() => expect(document.querySelector("[data-cited]")?.textContent).toBe("b"));
  });

  it("shows why an answer failed and lets the question be asked again", async () => {
    vi.stubGlobal("fetch", fakeApi('event: error\ndata: {"message":"model crashed"}'));
    await openRepo();
    ask("Anything?");
    expect((await screen.findByRole("alert")).textContent).toContain("model crashed");
    expect((screen.getByLabelText("Question") as HTMLTextAreaElement).disabled).toBe(false);
  });
});
