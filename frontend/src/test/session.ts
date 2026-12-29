import { vi } from "vitest";
import type { CurrentSession } from "../session/session";

export const ALICE_SESSION: CurrentSession = {
  engineer: {
    id: "00000000-0000-0000-0000-0000000000a1",
    email: "alice.moreau@example.com",
    display_name: "Alice Moreau",
  },
  csrf_token: "csrf-alice",
};

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

/** Answers the investigation list and customer search with no results and others with `404`. */
function defaultHandler(url: string): Response {
  const isList = url.startsWith("/api/investigations?") || url.startsWith("/api/customers?");
  return isList ? jsonResponse([]) : jsonResponse({}, 404);
}

/**
 * Stubs `fetch` so that `GET /api/auth/me` returns `session`, or `401` when it is `null`. Other
 * requests are answered by `handler`, which by default lists no investigations or customers and
 * answers everything else with `404`.
 */
export function mockApi(
  session: CurrentSession | null = ALICE_SESSION,
  handler: (url: string, init: RequestInit) => Response | Promise<Response> = defaultHandler,
) {
  const fetchMock = vi.fn(async (url: string, init: RequestInit = {}) => {
    if (url === "/api/auth/me") {
      return session ? jsonResponse(session) : jsonResponse({ detail: "Not authenticated." }, 401);
    }
    return handler(url, init);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}
