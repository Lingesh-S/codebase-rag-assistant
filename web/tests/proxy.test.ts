// @vitest-environment node
import { afterEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";
import { GET, POST } from "@/app/api/[...path]/route";

const context = (...path: string[]) => ({ params: Promise.resolve({ path }) });

afterEach(() => vi.unstubAllGlobals());

describe("API proxy", () => {
  it("forwards the path and query to the API", async () => {
    const fetched = vi.fn(async (url: string) => new Response(JSON.stringify({ url })));
    vi.stubGlobal("fetch", fetched);
    const response = await GET(new NextRequest("http://localhost:3000/api/repos/r/file?path=a%2Fb.py"), context("repos", "r", "file"));
    expect((await response.json()).url).toBe("http://127.0.0.1:8000/repos/r/file?path=a%2Fb.py");
  });

  it("refuses a write sent from another site", async () => {
    const fetched = vi.fn();
    vi.stubGlobal("fetch", fetched);
    const request = new NextRequest("http://localhost:3000/api/repos", {
      method: "POST",
      headers: { origin: "https://example.com", host: "localhost:3000" },
      body: "{}",
    });
    expect((await POST(request, context("repos"))).status).toBe(403);
    expect(fetched).not.toHaveBeenCalled();
  });

  it("says so when the API is not running", async () => {
    vi.stubGlobal("fetch", async () => {
      throw new TypeError("fetch failed");
    });
    const response = await GET(new NextRequest("http://localhost:3000/api/health"), context("health"));
    expect(response.status).toBe(502);
    expect((await response.json()).detail).toContain("Cannot reach the API");
  });
});
