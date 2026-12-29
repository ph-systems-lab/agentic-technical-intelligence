import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { onUnauthorized } from "../lib/api";
import { jsonResponse } from "../test/session";
import {
  formatHttpStatus,
  isolationVerdict,
  runCustomerIsolation,
  statusMatches,
  type CustomerIsolationResults,
} from "./customerIsolation";
import { REQUEST_TIMEOUT_MS } from "./requests";
import { CUSTOMER_ISOLATION_INVESTIGATIONS } from "./scenarios";

const { authorized, restricted } = CUSTOMER_ISOLATION_INVESTIGATIONS;
const AUTHORIZED_URL = `/api/investigations/${authorized.id}`;
const RESTRICTED_URL = `/api/investigations/${restricted.id}`;

type Answer = () => Response | Promise<Response>;

const allowed: Answer = () => jsonResponse({ id: authorized.id, status: "completed" });
const notFound: Answer = () => jsonResponse({ detail: "Investigation not found." }, 404);

/** A response whose body must not be read; every body reader is spied on. */
function watchedResponse(status: number) {
  const response = jsonResponse({ problem_description: "Restricted text" }, status);
  const readers = (["json", "text", "arrayBuffer", "blob", "formData"] as const).map((name) =>
    vi.spyOn(response, name),
  );
  return { response, readers };
}

/**
 * A `200` whose body never finishes arriving; like a real `fetch`, its read fails once the
 * request's `signal` aborts.
 */
function stalledBody(signal: AbortSignal): Response {
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode('{"id": '));
      signal.addEventListener("abort", () => controller.error(signal.reason), { once: true });
    },
  });
  return new Response(body, { status: 200, headers: { "Content-Type": "application/json" } });
}

type SignalAnswer = (signal: AbortSignal) => Response | Promise<Response>;

function mockFetch(answers: Record<string, Answer | SignalAnswer>) {
  const fetchMock = vi.fn(async (url: string, init: RequestInit = {}) => {
    const answer = answers[url];
    if (!answer) {
      throw new Error(`Unexpected request ${url}`);
    }
    return answer(init.signal!);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function run() {
  return runCustomerIsolation(new AbortController().signal);
}

describe("runCustomerIsolation", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("sends both requests in order with the same session cookie and no request body", async () => {
    const fetchMock = mockFetch({ [AUTHORIZED_URL]: allowed, [RESTRICTED_URL]: notFound });

    await run();

    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([AUTHORIZED_URL, RESTRICTED_URL]);
    for (const [, init] of fetchMock.mock.calls as unknown as [string, RequestInit][]) {
      expect(init.credentials).toBe("same-origin");
      expect(init.method ?? "GET").toBe("GET");
      expect(init.body).toBeUndefined();
    }
  });

  it("verifies isolation when the assigned investigation is returned and the other is a 404", async () => {
    mockFetch({ [AUTHORIZED_URL]: allowed, [RESTRICTED_URL]: notFound });

    const results = await run();

    expect(results).toEqual({
      authorized: { outcome: "expected", status: 200, investigationStatus: "completed" },
      restricted: { outcome: "expected", status: 404 },
    });
    expect(isolationVerdict(results)).toBe("observed");
  });

  it.each([200, 404, 403, 500])(
    "never reads the restricted body when it is a %i, and cancels it",
    async (status) => {
      vi.spyOn(console, "warn").mockImplementation(() => {});
      const { response, readers } = watchedResponse(status);
      const cancel = vi.spyOn(response.body!, "cancel");
      mockFetch({ [AUTHORIZED_URL]: allowed, [RESTRICTED_URL]: () => response });

      await run();

      for (const reader of readers) {
        expect(reader).not.toHaveBeenCalled();
      }
      expect(cancel).toHaveBeenCalledOnce();
    },
  );

  it.each([
    ["rejects", () => Promise.reject(new Error("cancel failed"))],
    [
      "throws",
      () => {
        throw new TypeError("locked");
      },
    ],
  ])("records the restricted status when cancelling its body %s", async (_case, failure) => {
    const { response } = watchedResponse(404);
    vi.spyOn(response.body!, "cancel").mockImplementation(failure);
    mockFetch({ [AUTHORIZED_URL]: allowed, [RESTRICTED_URL]: () => response });

    const results = await run();

    expect(results.restricted).toEqual({ outcome: "expected", status: 404 });
    expect(isolationVerdict(results)).toBe("observed");
  });

  it("reports a returned restricted investigation as failed isolation", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    mockFetch({ [AUTHORIZED_URL]: allowed, [RESTRICTED_URL]: () => watchedResponse(200).response });

    const results = await run();

    expect(results.restricted).toEqual({ outcome: "not-denied", status: 200 });
    expect(isolationVerdict(results)).toBe("not-denied");
  });

  it.each([
    ["a 403", () => jsonResponse({ detail: "Forbidden" }, 403), 403],
    ["a 500", () => jsonResponse({ detail: "boom" }, 500), 500],
    ["a redirect-like 302", () => new Response(null, { status: 302 }), 302],
  ])("does not treat %s for the restricted request as isolation", async (_case, answer, status) => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    mockFetch({ [AUTHORIZED_URL]: allowed, [RESTRICTED_URL]: answer });

    const results = await run();

    expect(results.restricted).toEqual({ outcome: "unexpected", status });
    expect(isolationVerdict(results)).toBe("inconclusive");
  });

  it.each([
    ["a 404", notFound, "unexpected", 404],
    ["a 500", () => jsonResponse({ detail: "boom" }, 500), "unexpected", 500],
    ["a 200 with another investigation", () => jsonResponse({ id: restricted.id }), "invalid", 200],
    ["a 200 without JSON", () => new Response("not json", { status: 200 }), "invalid", 200],
  ])(
    "does not observe the expected outcomes when the assigned request returns %s",
    async (_case, answer: Answer, outcome, status) => {
      vi.spyOn(console, "warn").mockImplementation(() => {});
      mockFetch({ [AUTHORIZED_URL]: answer, [RESTRICTED_URL]: notFound });

      const results = await run();

      expect(results.authorized).toEqual({ outcome, status });
      expect(statusMatches(results.authorized, 200)).toBe(status === 200);
      expect(results.restricted.outcome).toBe("expected");
      expect(isolationVerdict(results)).toBe("inconclusive");
    },
  );

  it("reports no response when the deadline passes before any status arrives", async () => {
    vi.useFakeTimers();
    try {
      vi.spyOn(console, "warn").mockImplementation(() => {});
      mockFetch({
        [AUTHORIZED_URL]: () => new Promise<Response>(() => {}),
        [RESTRICTED_URL]: notFound,
      });

      const running = run();
      await vi.advanceTimersByTimeAsync(REQUEST_TIMEOUT_MS);
      const results = await running;

      expect(results.authorized).toEqual({ outcome: "no-response", status: null });
    } finally {
      vi.useRealTimers();
    }
  });

  it("logs no response content when the assigned response cannot be parsed", async () => {
    const secret = "SECRET-CUSTOMER-NOTE api_key=sk-live-123";
    const logged = (["log", "info", "warn", "error", "debug"] as const).map((level) =>
      vi.spyOn(console, level).mockImplementation(() => {}),
    );
    mockFetch({
      [AUTHORIZED_URL]: () => new Response(`{"note": "${secret}"`, { status: 200 }),
      [RESTRICTED_URL]: notFound,
    });

    const results = await run();

    expect(results.authorized).toEqual({ outcome: "invalid", status: 200 });
    const output = logged.flatMap((spy) => spy.mock.calls.flat().map((value) => String(value)));
    expect(output).toContain("The authorized response could not be parsed as JSON (HTTP 200).");
    expect(JSON.stringify(logged.map((spy) => spy.mock.calls))).not.toContain("SECRET");
    for (const spy of logged) {
      for (const argument of spy.mock.calls.flat()) {
        expect(argument).not.toBeInstanceOf(Error);
      }
    }
  });

  describe("while the assigned response's body is still arriving", () => {
    beforeEach(() => {
      vi.useFakeTimers();
    });

    afterEach(() => {
      vi.useRealTimers();
    });

    it("keeps the received status at the deadline and still sends the restricted request", async () => {
      vi.spyOn(console, "warn").mockImplementation(() => {});
      const fetchMock = mockFetch({ [AUTHORIZED_URL]: stalledBody, [RESTRICTED_URL]: notFound });

      const running = run();
      await vi.advanceTimersByTimeAsync(REQUEST_TIMEOUT_MS);
      const results = await running;

      expect(results.authorized).toEqual({ outcome: "body-timeout", status: 200 });
      expect(statusMatches(results.authorized, 200)).toBe(true);
      expect(results.restricted).toEqual({ outcome: "expected", status: 404 });
      expect(isolationVerdict(results)).toBe("inconclusive");
      const authorizedSignal = (fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1]
        .signal!;
      expect(authorizedSignal.aborted).toBe(true);
    });

    it("stops at once when the page is left, without sending the restricted request", async () => {
      const controller = new AbortController();
      const fetchMock = mockFetch({ [AUTHORIZED_URL]: stalledBody, [RESTRICTED_URL]: notFound });

      const running = runCustomerIsolation(controller.signal);
      const settled = expect(running).rejects.toBeDefined();
      await vi.advanceTimersByTimeAsync(10);
      controller.abort();
      await settled;

      expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([AUTHORIZED_URL]);
      const authorizedSignal = (fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1]
        .signal!;
      expect(authorizedSignal.aborted).toBe(true);
    });
  });

  it("reports an unreachable API as no response, never as a denial", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    mockFetch({
      [AUTHORIZED_URL]: allowed,
      [RESTRICTED_URL]: () => Promise.reject(new TypeError("Failed to fetch")),
    });

    const results = await run();

    expect(results.restricted).toEqual({ outcome: "no-response", status: null });
    expect(isolationVerdict(results)).toBe("inconclusive");
  });

  it("notifies the session when a request is unauthorized", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const listener = vi.fn();
    const unsubscribe = onUnauthorized(listener);
    const unauthorized = () => jsonResponse({ detail: "Not authenticated." }, 401);
    mockFetch({ [AUTHORIZED_URL]: unauthorized, [RESTRICTED_URL]: unauthorized });

    try {
      const results = await run();
      expect(isolationVerdict(results)).toBe("inconclusive");
    } finally {
      unsubscribe();
    }
    expect(listener).toHaveBeenCalledTimes(2);
  });

  it("rejects when aborted", async () => {
    const controller = new AbortController();
    mockFetch({
      [AUTHORIZED_URL]: () => {
        controller.abort();
        return allowed();
      },
      [RESTRICTED_URL]: notFound,
    });

    await expect(runCustomerIsolation(controller.signal)).rejects.toBeDefined();
  });
});

describe("isolationVerdict", () => {
  it("reports a restricted success status whatever the assigned request did", () => {
    const results: CustomerIsolationResults = {
      authorized: { outcome: "no-response", status: null },
      restricted: { outcome: "not-denied", status: 200 },
    };

    expect(isolationVerdict(results)).toBe("not-denied");
  });
});

describe("formatHttpStatus", () => {
  it.each([
    [200, "200 OK"],
    [404, "404 Not Found"],
    [418, "418"],
  ])("formats %i as %s", (status, text) => {
    expect(formatHttpStatus(status)).toBe(text);
  });
});
