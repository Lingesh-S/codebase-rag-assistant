import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Workspace } from "@/components/workspace";
import { matchFiles } from "@/lib/match";

vi.mock("@/lib/highlight", () => ({
  highlight: async (code: string) => code.split("\n").map((text) => [{ text }]),
}));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const paths = ["web/oauth_helper.js", "inventory/storage.py", "inventory/auth.py", "README.md"];

describe("matchFiles", () => {
  it("ranks a file whose name starts with the query first", () => {
    expect(matchFiles("auth", paths)[0]).toBe("inventory/auth.py");
    expect(matchFiles("auth", paths)).toContain("web/oauth_helper.js");
  });

  it("matches letters in order across the path", () => {
    expect(matchFiles("invsto", paths)).toEqual(["inventory/storage.py"]);
  });

  it("lists files when nothing is typed and none when nothing matches", () => {
    expect(matchFiles("", paths, 2)).toEqual(paths.slice(0, 2));
    expect(matchFiles("zzz", paths)).toEqual([]);
  });
});

const repo = { id: "r1", name: "shop", kind: "folder", location: "/shop", status: "ready", stats: null, job_id: null };
type Calls = { url: string; init?: RequestInit }[];

function fakeApi(calls: Calls) {
  return vi.fn(async (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    if (url === "/api/auth/me") return Response.json({ configured: false, user: null });
    if (url === "/api/repos/r1/threads") return Response.json([]);
    if (url === "/api/repos" && init?.method === "GET") return Response.json([]);
    if (url === "/api/repos") return Response.json(repo);
    if (url === "/api/repos/r1") return Response.json(repo);
    if (url === "/api/repos/r1/files") return Response.json([{ path: "pkg/auth.py", language: "python" }]);
    if (url === "/api/repos/r1/chat") return new Response('event: token\ndata: {"text":"It is in auth.py."}\n\nevent: done\ndata: {"model":"m"}\n\n');
    return Response.json({ path: "pkg/auth.py", language: "python", content: "a\nb" });
  });
}

async function openRepo(calls: Calls) {
  Element.prototype.scrollIntoView = vi.fn();
  vi.stubGlobal("fetch", fakeApi(calls));
  render(<Workspace />);
  fireEvent.change(screen.getByLabelText("Folder path or GitHub URL"), { target: { value: "/shop" } });
  fireEvent.click(screen.getByRole("button", { name: "Open repository" }));
  await screen.findByRole("button", { name: "pkg" });
}

// The shortcut listener is attached in an effect just after the workspace renders, and the dialog mounts its
// content a moment after opening, so press Ctrl K until the box is there rather than expecting it at once.
async function find(text: string) {
  const box = await waitFor(() => {
    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    return screen.getByLabelText("Find a file or ask a question");
  });
  fireEvent.change(box, { target: { value: text } });
  fireEvent.keyDown(box, { key: "Enter" });
}

describe("QuickOpen", () => {
  it("opens the best matching file with Ctrl K and shows it in the code pane", async () => {
    await openRepo([]);
    await find("auth");
    await waitFor(() => expect(screen.getAllByTitle("pkg/auth.py").some((el) => el.tagName === "H2")).toBe(true));
    expect(screen.getByRole("radio", { name: "Code" }).getAttribute("aria-checked")).toBe("true");
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("asks the text as a question when no file matches", async () => {
    const calls: Calls = [];
    await openRepo(calls);
    await find("where is login");
    await screen.findByText(/It is in auth.py/);
    const chat = calls.find((c) => c.url === "/api/repos/r1/chat");
    expect(JSON.parse(String(chat?.init?.body)).question).toBe("where is login");
    expect(screen.getByRole("radio", { name: "Chat" }).getAttribute("aria-checked")).toBe("true");
  });

  it("opens from the search button in the top bar", async () => {
    await openRepo([]);
    fireEvent.click(screen.getByRole("button", { name: /Search files or ask a question/ }));
    expect(await screen.findByRole("dialog")).toBeTruthy();
  });
});
