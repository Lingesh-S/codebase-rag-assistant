// web/src/app/api/[...path]/route.ts
// Forwards to the Python API, so the browser talks to one origin and the answer stream passes straight through.

import { NextRequest } from "next/server";

type Context = { params: Promise<{ path: string[] }> };

async function forward(request: NextRequest, context: Context): Promise<Response> {
  const origin = request.headers.get("origin");
  // The API can read folders on this machine, so another site must not be able to write to it through here.
  if (request.method !== "GET" && origin && new URL(origin).host !== request.headers.get("host")) {
    return Response.json({ detail: "Requests from other sites are not allowed" }, { status: 403 });
  }
  const api = process.env.RAG_API_URL || "http://127.0.0.1:8000";
  const { path } = await context.params;
  const headers = new Headers();
  for (const name of ["content-type", "cookie"]) {
    const value = request.headers.get(name);
    if (value) headers.set(name, value);
  }
  const bodyless = request.method === "GET" || request.method === "DELETE";
  try {
    const response = await fetch(`${api}/${path.map(encodeURIComponent).join("/")}${request.nextUrl.search}`, {
      method: request.method,
      headers,
      body: bodyless ? undefined : await request.text(),
      signal: request.signal,
      cache: "no-store",
      // Sign-in answers with redirects and a session cookie, which belong to the browser, not to this hop.
      redirect: "manual",
    });
    const out = new Headers({
      "content-type": response.headers.get("content-type") ?? "application/json",
      "cache-control": "no-cache, no-transform",
    });
    const location = response.headers.get("location");
    if (location) out.set("location", location);
    for (const cookie of response.headers.getSetCookie()) out.append("set-cookie", cookie);
    return new Response(response.status === 204 ? null : response.body, { status: response.status, headers: out });
  } catch {
    return Response.json({ detail: `Cannot reach the API at ${api}. Start it with: python -m api` }, { status: 502 });
  }
}

export const GET = forward;
export const POST = forward;
export const DELETE = forward;
