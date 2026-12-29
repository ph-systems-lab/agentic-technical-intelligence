import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, apiRequest, onUnauthorized } from "./api";

function mockFetch(response: Response) {
  const fetchMock = vi.fn().mockResolvedValue(response);
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("apiRequest", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("returns parsed JSON from the API base path", async () => {
    const fetchMock = mockFetch(jsonResponse({ status: "ok" }));

    const result = await apiRequest<{ status: string }>("/health");

    expect(result).toEqual({ status: "ok" });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/health");
    expect(init).toMatchObject({ method: "GET", credentials: "same-origin" });
    expect(init.headers).not.toHaveProperty("X-CSRF-Token");
  });

  it("sends a JSON body and the CSRF token", async () => {
    const fetchMock = mockFetch(jsonResponse({ id: "1" }, 201));

    await apiRequest("/investigations", {
      method: "POST",
      body: { problem_description: "HTTP 401" },
      csrfToken: "token-123",
    });

    const [, init] = fetchMock.mock.calls[0];
    expect(init.body).toBe(JSON.stringify({ problem_description: "HTTP 401" }));
    expect(init.headers).toMatchObject({
      "Content-Type": "application/json",
      "X-CSRF-Token": "token-123",
    });
  });

  it("returns undefined for 204 responses", async () => {
    mockFetch(new Response(null, { status: 204 }));

    await expect(apiRequest("/auth/logout", { method: "POST" })).resolves.toBeUndefined();
  });

  it("throws ApiError with the status and FastAPI detail", async () => {
    mockFetch(jsonResponse({ detail: "Not authenticated" }, 401));

    const error = await apiRequest("/investigations").catch((caught: unknown) => caught);

    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 401, detail: "Not authenticated" });
  });

  it("throws ApiError without detail when the error body is not JSON", async () => {
    mockFetch(new Response("Bad gateway", { status: 502 }));

    const error = await apiRequest("/investigations").catch((caught: unknown) => caught);

    expect(error).toMatchObject({ status: 502, detail: undefined });
  });

  it("notifies unauthorized listeners only for 401 responses", async () => {
    const listener = vi.fn();
    const unsubscribe = onUnauthorized(listener);

    mockFetch(jsonResponse({ detail: "Forbidden" }, 403));
    await apiRequest("/investigations").catch(() => undefined);
    expect(listener).not.toHaveBeenCalled();

    mockFetch(jsonResponse({ detail: "Not authenticated." }, 401));
    await apiRequest("/investigations").catch(() => undefined);
    expect(listener).toHaveBeenCalledTimes(1);

    unsubscribe();
    await apiRequest("/investigations").catch(() => undefined);
    expect(listener).toHaveBeenCalledTimes(1);
  });
});
