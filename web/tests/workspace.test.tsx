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

type Calls = { url: string; init?: RequestInit }[];

function fakeApi(chat: string, extra: (url: string, init?: RequestInit) => Response | undefined = () => undefined, calls: Calls = []) {
  let created = "";
  return vi.fn(async (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    const handled = extra(url, init);
    if (handled) return handled;
    if (url === "/api/auth/me") return Response.json({ configured: false, user: null });
    if (url === "/api/repos/r1/threads" && init?.method !== "POST")
      return Response.json(created ? [{ id: "t-new", title: created, message_count: 2, updated_at: "" }] : []);
    if (url === "/api/repos/r1/threads") {
      created = "How are passwords hashed?"; // what the API titles it once the first question is saved
      return Response.json({ id: "t-new", title: "", messages: [] }, { status: 201 });
    }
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
  it("offers the folder the API is limited to", async () => {
    const limited = (url: string) => (url === "/api/health" ? Response.json({ status: "ok", folder: "/workspace" }) : undefined);
    vi.stubGlobal("fetch", fakeApi(answer, limited));
    render(<Workspace />);
    expect(await screen.findByRole("button", { name: "/workspace" })).toBeTruthy();
  });

  it("indexes a repo, answers and opens the cited line", async () => {
    vi.stubGlobal("fetch", fakeApi(answer));
    await openRepo();
    ask("How are passwords hashed?");
    fireEvent.click(await screen.findByRole("button", { name: "Source 1: pkg/auth.py lines 2 to 2" }));
    await waitFor(() => expect(document.querySelector("[data-cited]")?.textContent).toBe("b"));
  });

  it("shows the repository's index state and size in the top bar", async () => {
    const sized = (url: string) =>
      url === "/api/repos/r1" ? Response.json({ ...repo, status: "ready", stats: { total_files: 11, total_chunks: 20 } }) : undefined;
    vi.stubGlobal("fetch", fakeApi(answer, sized));
    await openRepo();
    expect(screen.getByText("Ready · 11 files · 20 chunks")).toBeTruthy();
  });

  it("goes back to the start page from the brand", async () => {
    vi.stubGlobal("fetch", fakeApi(answer));
    await openRepo();
    fireEvent.click(screen.getByTitle("Back to the start page"));
    expect(await screen.findByLabelText("Folder path or GitHub URL")).toBeTruthy();
  });

  it("sums up the steps, names the model and time, and copies the answer", async () => {
    const writeText = vi.fn(async () => undefined);
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
    vi.stubGlobal("fetch", fakeApi(answer));
    await openRepo();
    ask("How are passwords hashed?");
    expect(await screen.findByText(/^Agent · \d+(\.\d)? s$/)).toBeTruthy();
    expect(screen.getByText("Searched the code")).toBeTruthy();
    expect(screen.getByText("m")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Copy answer" }));
    expect(writeText).toHaveBeenCalledWith("PBKDF2 is used [1].");
  });

  it("asks in quick mode when Quick is chosen", async () => {
    const calls: Calls = [];
    vi.stubGlobal("fetch", fakeApi(answer, () => undefined, calls));
    await openRepo();
    fireEvent.click(screen.getByRole("radio", { name: "Quick" }));
    ask("Anything?");
    await screen.findByText(/PBKDF2 is used/);
    const chat = calls.find((c) => c.url === "/api/repos/r1/chat");
    expect(JSON.parse(String(chat?.init?.body)).mode).toBe("oneshot");
  });

  it("shows why an answer failed and lets the question be asked again", async () => {
    vi.stubGlobal("fetch", fakeApi('event: error\ndata: {"message":"model crashed"}'));
    await openRepo();
    ask("Anything?");
    expect((await screen.findByRole("alert")).textContent).toContain("model crashed");
    expect((screen.getByLabelText("Question") as HTMLTextAreaElement).disabled).toBe(false);
  });
});

const saved = {
  id: "t1",
  title: "How are passwords hashed?",
  messages: [
    { role: "user", content: "How are passwords hashed?", sources: [] },
    {
      role: "assistant",
      content: "With PBKDF2 [1].",
      sources: [{ n: 1, source: "pkg/auth.py", start_line: 2, end_line: 2, symbol: "", language: "python", code: "" }],
    },
  ],
};

describe("Sign-in and saved threads", () => {
  it("offers GitHub sign-in when the API has it configured", async () => {
    vi.stubGlobal("fetch", fakeApi(answer, (url) => (url === "/api/auth/me" ? Response.json({ configured: true, user: null }) : undefined)));
    render(<Workspace />);
    const link = await screen.findByRole("link", { name: "Sign in with GitHub" });
    expect(link.getAttribute("href")).toBe("/api/auth/github/login?next=%2F");
  });

  it("shows who is signed in and signs out", async () => {
    const calls: Calls = [];
    const user = { login: "octo", name: "Octo Cat", avatar_url: "" };
    vi.stubGlobal("fetch", fakeApi(answer, (url) => (url === "/api/auth/me" ? Response.json({ configured: true, user }) : undefined), calls));
    render(<Workspace />);
    expect(await screen.findByText("octo")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Sign out" }));
    await waitFor(() => expect(calls.some((c) => c.url === "/api/auth/logout" && c.init?.method === "POST")).toBe(true));
  });

  it("saves a new conversation as a thread", async () => {
    const calls: Calls = [];
    vi.stubGlobal("fetch", fakeApi(answer, () => undefined, calls));
    await openRepo();
    await screen.findByLabelText("Saved threads"); // the thread list has loaded
    ask("How are passwords hashed?");
    await screen.findByText(/PBKDF2 is used/);
    const chat = calls.find((c) => c.url === "/api/repos/r1/chat");
    expect(JSON.parse(String(chat?.init?.body)).thread_id).toBe("t-new");
    expect((screen.getByLabelText("Saved threads") as HTMLSelectElement).selectedOptions[0].textContent).toBe(
      "How are passwords hashed?",
    );
  });

  it("reopens a saved thread with its answers and citations", async () => {
    const extra = (url: string, init?: RequestInit) => {
      if (url === "/api/repos/r1/threads" && init?.method !== "POST")
        return Response.json([{ id: "t1", title: saved.title, message_count: 2, updated_at: "2026-12-19T10:00:00+00:00" }]);
      if (url === "/api/threads/t1") return Response.json(saved);
      return undefined;
    };
    vi.stubGlobal("fetch", fakeApi(answer, extra));
    await openRepo();
    fireEvent.change(await screen.findByLabelText("Saved threads"), { target: { value: "t1" } });
    expect(await screen.findByText(/With PBKDF2/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Source 1: pkg/auth.py lines 2 to 2" }));
    await waitFor(() => expect(document.querySelector("[data-cited]")?.textContent).toBe("b"));
  });

  it("keeps chatting without saving when threads need sign-in", async () => {
    const calls: Calls = [];
    const extra = (url: string) =>
      url === "/api/repos/r1/threads" ? Response.json({ detail: "Sign in with GitHub to save threads" }, { status: 401 }) : undefined;
    vi.stubGlobal("fetch", fakeApi(answer, extra, calls));
    await openRepo();
    expect(await screen.findByText("Sign in to save threads")).toBeTruthy();
    ask("How are passwords hashed?");
    await screen.findByText(/PBKDF2 is used/);
    const chat = calls.find((c) => c.url === "/api/repos/r1/chat");
    expect(JSON.parse(String(chat?.init?.body)).thread_id).toBeUndefined();
  });
});
