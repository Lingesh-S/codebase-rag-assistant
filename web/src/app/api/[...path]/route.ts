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
  const type = request.headers.get("content-type");
  try {
    const response = await fetch(`${api}/${path.map(encodeURIComponent).join("/")}${request.nextUrl.search}`, {
      method: request.method,
      headers: type ? { "content-type": type } : undefined,
      body: request.method === "GET" ? undefined : await request.text(),
      signal: request.signal,
      cache: "no-store",
    });
    return new Response(response.body, {
      status: response.status,
      headers: {
        "content-type": response.headers.get("content-type") ?? "application/json",
        "cache-control": "no-cache, no-transform",
      },
    });
  } catch {
    return Response.json({ detail: `Cannot reach the API at ${api}. Start it with: python -m api` }, { status: 502 });
  }
}

export const GET = forward;
export const POST = forward;
