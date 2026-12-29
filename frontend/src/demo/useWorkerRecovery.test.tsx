import { act, renderHook } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { InvestigationStatus } from "../investigations/investigations";
import { SessionContext, type SessionContextValue } from "../session/session";
import { ALICE_SESSION, jsonResponse, mockApi } from "../test/session";
import { MAX_ATTEMPTS, REQUEST_TIMEOUT_MS, RETRY_DELAY_MS } from "./requests";
import { PHASE_TIMEOUTS_MS, POLL_INTERVAL_MS, useWorkerRecovery } from "./useWorkerRecovery";
import type { RecoveryPhase, WorkerRecovery } from "./workerRecovery";

const ID = "77777777-7777-7777-7777-777777777777";
const STATE_URL = `/api/demo/worker-recovery/${ID}`;
const INTERRUPTION_URL = `${STATE_URL}/interruption`;

function recovery(phase: RecoveryPhase): WorkerRecovery {
  const interrupted = phase !== "requested" && phase !== "not_interrupted";
  return {
    investigation_id: ID,
    investigation_status:
      phase === "recovered" ? "completed" : phase === "recovery_failed" ? "failed" : "running",
    phase,
    requested_at: "2026-11-25T10:01:00Z",
    requested_attempt: 1,
    interrupted_at: interrupted ? "2026-11-25T10:01:01Z" : null,
    interrupted_attempt: interrupted ? 1 : null,
    current_attempt: phase === "requested" || phase === "interrupted" ? 1 : 2,
    lease_expires_at: "2026-11-25T10:01:30Z",
  };
}

type Answer = () => Response | Promise<Response>;

const notRequested: Answer = () => jsonResponse({ detail: "No interruption was requested." }, 404);
const phase =
  (value: RecoveryPhase): Answer =>
  () =>
    jsonResponse(recovery(value));
const conflict: Answer = () =>
  jsonResponse({ detail: "No worker is executing the investigation." }, 409);
const serverError: Answer = () => jsonResponse({ detail: "boom" }, 500);

/**
 * Serves `GET` of the recovery state with `api.state` and `POST` of the interruption with
 * `api.interrupt`; both can be changed while a test runs. A `POST` that is answered `202` makes
 * later reads return the stored request.
 */
function serve(state: Answer = notRequested, interrupt: Answer = phase("requested")) {
  const api = { state, interrupt };
  const fetchMock = mockApi(undefined, async (url, init) => {
    if (url === INTERRUPTION_URL && init.method === "POST") {
      const response = await api.interrupt();
      if (response.status === 202 || response.ok) {
        const stored = (await response.clone().json()) as WorkerRecovery;
        api.state = () => jsonResponse(stored);
      }
      return response;
    }
    if (url === STATE_URL) {
      return api.state();
    }
    return jsonResponse({}, 404);
  });
  return { api, fetchMock };
}

function requests(fetchMock: ReturnType<typeof mockApi>, method: "GET" | "POST") {
  return fetchMock.mock.calls.filter(
    ([url, init]) =>
      (method === "POST" ? url === INTERRUPTION_URL : url === STATE_URL) &&
      (init?.method ?? "GET") === method,
  );
}

const session: SessionContextValue = {
  state: { status: "authenticated", session: ALICE_SESSION },
  logout: async () => {},
  retry: () => {},
};

function wrapper({ children }: { children: ReactNode }) {
  return <SessionContext.Provider value={session}>{children}</SessionContext.Provider>;
}

interface Props {
  status: InvestigationStatus;
  observedToolResult: boolean;
}

function renderRecovery(initial: Props) {
  return renderHook((props: Props) => useWorkerRecovery({ investigationId: ID, ...props }), {
    wrapper,
    initialProps: initial,
  });
}

/** Lets timers due within `ms` fire and settles the requests they send. */
async function elapse(ms = 0) {
  await act(() => vi.advanceTimersByTimeAsync(ms));
}

const AT_PROCESSING_POINT: Props = { status: "running", observedToolResult: true };

describe("useWorkerRecovery", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.spyOn(console, "warn").mockImplementation(() => {});
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it.each([
    ["queued", { status: "pending", observedToolResult: false }],
    ["running without an observed tool result", { status: "running", observedToolResult: false }],
  ] as const)("waits without interrupting while the investigation is %s", async (_case, props) => {
    const { fetchMock } = serve();
    const { result } = renderRecovery(props);

    await elapse(10 * POLL_INTERVAL_MS);

    expect(result.current.progress).toEqual({ stage: "waiting" });
    expect(requests(fetchMock, "POST")).toHaveLength(0);
  });

  it("requests the interruption once the investigation is running with evidence", async () => {
    const { fetchMock } = serve();
    const { result, rerender } = renderRecovery({ status: "running", observedToolResult: false });
    await elapse();

    rerender(AT_PROCESSING_POINT);
    await elapse();

    const posts = requests(fetchMock, "POST");
    expect(posts).toHaveLength(1);
    expect(new Headers(posts[0][1]?.headers).get("X-CSRF-Token")).toBe(ALICE_SESSION.csrf_token);
    expect(result.current.progress).toEqual({
      stage: "tracking",
      recovery: expect.objectContaining(recovery("requested")),
      timedOut: false,
    });
  });

  it("follows each phase the API reports and stops polling once recovered", async () => {
    const { api, fetchMock } = serve();
    const { result } = renderRecovery(AT_PROCESSING_POINT);
    await elapse();

    for (const next of ["interrupted", "reclaimed", "recovered"] as const) {
      api.state = phase(next);
      await elapse(POLL_INTERVAL_MS);
      expect(result.current.progress).toEqual({
        stage: "tracking",
        recovery: expect.objectContaining(recovery(next)),
        timedOut: false,
      });
    }
    const reads = requests(fetchMock, "GET").length;
    await elapse(10 * POLL_INTERVAL_MS);

    expect(requests(fetchMock, "GET")).toHaveLength(reads);
    expect(requests(fetchMock, "POST")).toHaveLength(1);
  });

  it("keeps following a reclaimed attempt for as long as it runs", async () => {
    serve(phase("reclaimed"));
    const { result } = renderRecovery(AT_PROCESSING_POINT);

    await elapse(30 * 60_000);

    expect(result.current.progress).toEqual({
      stage: "tracking",
      recovery: expect.objectContaining(recovery("reclaimed")),
      timedOut: false,
    });
  });

  it.each(["not_interrupted", "recovery_failed"] as const)(
    "reports the final %s phase without claiming recovery",
    async (final) => {
      const { api, fetchMock } = serve();
      const { result } = renderRecovery(AT_PROCESSING_POINT);
      await elapse();

      api.state = phase(final);
      await elapse(POLL_INTERVAL_MS);
      const reads = requests(fetchMock, "GET").length;
      await elapse(10 * POLL_INTERVAL_MS);

      expect(result.current.progress).toEqual({
        stage: "tracking",
        recovery: expect.objectContaining(recovery(final)),
        timedOut: false,
      });
      expect(requests(fetchMock, "GET")).toHaveLength(reads);
    },
  );

  it("resumes an interruption already requested, for example before a reload", async () => {
    const { fetchMock } = serve(phase("interrupted"));
    const { result } = renderRecovery(AT_PROCESSING_POINT);

    await elapse();

    expect(result.current.progress).toEqual({
      stage: "tracking",
      recovery: expect.objectContaining(recovery("interrupted")),
      timedOut: false,
    });
    expect(requests(fetchMock, "POST")).toHaveLength(0);
  });

  it("does not interrupt an investigation that has already ended", async () => {
    const { fetchMock } = serve();
    const { result } = renderRecovery({ status: "completed", observedToolResult: true });

    await elapse();

    expect(result.current.progress).toEqual({ stage: "missed" });
    expect(requests(fetchMock, "POST")).toHaveLength(0);
  });

  it("follows the stored interruption when the request conflicts with one", async () => {
    // Another tab, or an earlier request whose response was lost, stored it first.
    const { api, fetchMock } = serve(notRequested, () => {
      api.state = phase("requested");
      return jsonResponse({ detail: "The investigation was already interrupted." }, 409);
    });
    const { result } = renderRecovery(AT_PROCESSING_POINT);

    await elapse();

    expect(result.current.progress).toMatchObject({ stage: "tracking", timedOut: false });
    expect(requests(fetchMock, "POST")).toHaveLength(1);
  });

  it.each([
    ["failed", serverError],
    ["was lost", () => Promise.reject(new TypeError("Failed to fetch"))],
  ])("follows a request that was stored although its response %s", async (_case, failure) => {
    const { api, fetchMock } = serve(notRequested, () => {
      api.state = phase("requested");
      return failure();
    });
    const { result } = renderRecovery(AT_PROCESSING_POINT);

    await elapse();

    expect(result.current.progress).toMatchObject({ stage: "tracking" });
    expect(requests(fetchMock, "POST")).toHaveLength(1);
  });

  it("tries a refused request again, then follows it once accepted", async () => {
    const { api, fetchMock } = serve(notRequested, conflict);
    const { result } = renderRecovery(AT_PROCESSING_POINT);
    await elapse();
    expect(result.current.progress).toEqual({ stage: "requesting" });

    api.interrupt = phase("requested");
    await elapse(RETRY_DELAY_MS);

    expect(result.current.progress).toMatchObject({ stage: "tracking" });
    expect(requests(fetchMock, "POST")).toHaveLength(2);
  });

  it("reports the API's reason after it keeps refusing the request", async () => {
    const { fetchMock } = serve(notRequested, conflict);
    const { result } = renderRecovery(AT_PROCESSING_POINT);

    await elapse(MAX_ATTEMPTS * RETRY_DELAY_MS);

    expect(result.current.progress).toEqual({
      stage: "rejected",
      reason: "No worker is executing the investigation.",
    });
    expect(requests(fetchMock, "POST")).toHaveLength(MAX_ATTEMPTS);
    await elapse(10 * RETRY_DELAY_MS);
    expect(requests(fetchMock, "POST")).toHaveLength(MAX_ATTEMPTS);
  });

  it("rides out transient read failures while following", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const { api } = serve(phase("interrupted"));
    const { result } = renderRecovery(AT_PROCESSING_POINT);
    await elapse();

    api.state = serverError;
    await elapse(POLL_INTERVAL_MS + RETRY_DELAY_MS);
    api.state = phase("reclaimed");
    await elapse(RETRY_DELAY_MS);

    expect(result.current.progress).toEqual({
      stage: "tracking",
      recovery: expect.objectContaining(recovery("reclaimed")),
      timedOut: false,
    });
  });

  it("reports an error after repeated failures and resumes on retry", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const { api } = serve(serverError);
    const { result } = renderRecovery(AT_PROCESSING_POINT);

    await elapse(MAX_ATTEMPTS * RETRY_DELAY_MS);
    expect(result.current.progress).toEqual({ stage: "failed", reason: "error" });

    api.state = phase("interrupted");
    act(() => result.current.retry());
    expect(result.current.progress).toEqual({ stage: "checking" });
    await elapse();

    expect(result.current.progress).toMatchObject({ stage: "tracking" });
  });

  it.each([
    ["forbidden", () => jsonResponse({ detail: "Demo Mode requires a demo operator." }, 403)],
    ["no longer accessible", () => jsonResponse({ detail: "Investigation not found." }, 404)],
  ])("stops as unavailable when the demonstration is %s", async (_case, interrupt) => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const { fetchMock } = serve(notRequested, interrupt);
    const { result } = renderRecovery(AT_PROCESSING_POINT);

    await elapse(10 * RETRY_DELAY_MS);

    expect(result.current.progress).toEqual({ stage: "failed", reason: "unavailable" });
    expect(requests(fetchMock, "POST")).toHaveLength(1);
  });

  it("stops silently when the session ends", async () => {
    const { api, fetchMock } = serve(phase("requested"));
    const { result } = renderRecovery(AT_PROCESSING_POINT);
    await elapse();

    api.state = () => jsonResponse({ detail: "Not authenticated." }, 401);
    await elapse(POLL_INTERVAL_MS);
    const reads = requests(fetchMock, "GET").length;
    await elapse(10 * POLL_INTERVAL_MS);

    expect(result.current.progress).toMatchObject({ stage: "tracking" });
    expect(requests(fetchMock, "GET")).toHaveLength(reads);
  });

  it("rejects a phase it does not know instead of misreporting it", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    serve(() => jsonResponse({ ...recovery("requested"), phase: "teleported" }));
    const { result } = renderRecovery(AT_PROCESSING_POINT);

    await elapse();

    expect(result.current.progress).toEqual({ stage: "failed", reason: "error" });
  });

  it.each(["requested", "interrupted"] as const)(
    "times out when the %s phase lasts too long, and resumes on retry",
    async (stuck) => {
      const { api, fetchMock } = serve(phase(stuck));
      const { result } = renderRecovery(AT_PROCESSING_POINT);
      await elapse();

      await elapse(PHASE_TIMEOUTS_MS[stuck]!);
      expect(result.current.progress).toEqual({
        stage: "tracking",
        recovery: expect.objectContaining(recovery(stuck)),
        timedOut: true,
      });
      const reads = requests(fetchMock, "GET").length;
      await elapse(10 * POLL_INTERVAL_MS);
      expect(requests(fetchMock, "GET")).toHaveLength(reads);

      api.state = phase("reclaimed");
      act(() => result.current.retry());
      await elapse();
      expect(result.current.progress).toEqual({
        stage: "tracking",
        recovery: expect.objectContaining(recovery("reclaimed")),
        timedOut: false,
      });
    },
  );

  it("reads the phase again when the investigation ends after timing out", async () => {
    const { api } = serve(phase("interrupted"));
    const { result, rerender } = renderRecovery(AT_PROCESSING_POINT);
    await elapse(PHASE_TIMEOUTS_MS.interrupted!);
    expect(result.current.progress).toMatchObject({ timedOut: true });

    api.state = phase("recovered");
    rerender({ status: "completed", observedToolResult: true });
    await elapse();

    expect(result.current.progress).toEqual({
      stage: "tracking",
      recovery: expect.objectContaining(recovery("recovered")),
      timedOut: false,
    });
  });

  it("stops polling and aborts its request once unmounted", async () => {
    const { fetchMock } = serve(phase("requested"));
    const { unmount } = renderRecovery(AT_PROCESSING_POINT);
    await elapse();

    unmount();
    const reads = requests(fetchMock, "GET").length;
    await elapse(10 * POLL_INTERVAL_MS);

    expect(requests(fetchMock, "GET")).toHaveLength(reads);
    expect(vi.getTimerCount()).toBe(0);
  });

  it.each([
    ["denied", () => jsonResponse({ detail: "Demo Mode requires a demo operator." }, 403)],
    ["disabled", () => jsonResponse({ detail: "Not Found" }, 404)],
    ["not the operator's", () => jsonResponse({ detail: "Investigation not found." }, 404)],
  ])("never requests an interruption when the first read is %s", async (_case, firstRead) => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const { fetchMock } = serve(firstRead);
    const { result } = renderRecovery(AT_PROCESSING_POINT);

    await elapse(10 * RETRY_DELAY_MS);

    expect(result.current.progress).toEqual({ stage: "failed", reason: "unavailable" });
    expect(requests(fetchMock, "POST")).toHaveLength(0);
  });

  it("abandons a stalled read after its deadline and reads again", async () => {
    const stalled: Answer = () => new Promise<Response>(() => {});
    const { api, fetchMock } = serve(stalled);
    const { result } = renderRecovery(AT_PROCESSING_POINT);
    await elapse();
    expect(result.current.progress).toEqual({ stage: "checking" });

    api.state = phase("interrupted");
    await elapse(REQUEST_TIMEOUT_MS + RETRY_DELAY_MS);

    expect(result.current.progress).toMatchObject({ stage: "tracking" });
    expect(requests(fetchMock, "GET").length).toBeGreaterThanOrEqual(2);
    expect(requests(fetchMock, "POST")).toHaveLength(0);
  });

  it("reports an error after every read stalls, leaving no timer behind", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    serve(() => new Promise<Response>(() => {}));
    const { result } = renderRecovery(AT_PROCESSING_POINT);

    await elapse(MAX_ATTEMPTS * (REQUEST_TIMEOUT_MS + RETRY_DELAY_MS));

    expect(result.current.progress).toEqual({ stage: "failed", reason: "error" });
    expect(vi.getTimerCount()).toBe(0);
  });

  it("follows an interruption whose request committed but never answered", async () => {
    // The API stores the request, but its response never arrives.
    const { api, fetchMock } = serve(notRequested, () => {
      api.state = phase("requested");
      return new Promise<Response>(() => {});
    });
    const { result } = renderRecovery(AT_PROCESSING_POINT);
    await elapse();
    expect(result.current.progress).toEqual({ stage: "requesting" });

    await elapse(REQUEST_TIMEOUT_MS);

    expect(result.current.progress).toMatchObject({ stage: "tracking", timedOut: false });
    expect(requests(fetchMock, "POST")).toHaveLength(1);
  });

  it("marks the phase as last known while reads keep failing", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const { api } = serve(phase("interrupted"));
    const { result } = renderRecovery(AT_PROCESSING_POINT);
    await elapse();

    api.state = serverError;
    await elapse(POLL_INTERVAL_MS);
    expect(result.current.progress).toMatchObject({ stage: "tracking", stale: true });

    api.state = phase("reclaimed");
    await elapse(RETRY_DELAY_MS);
    expect(result.current.progress).toEqual({
      stage: "tracking",
      recovery: expect.objectContaining(recovery("reclaimed")),
      timedOut: false,
    });
  });

  it("keeps the last recovery read after a later read fails", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const { api } = serve(phase("interrupted"));
    const { result } = renderRecovery(AT_PROCESSING_POINT);
    await elapse();

    api.state = serverError;
    await elapse(POLL_INTERVAL_MS + MAX_ATTEMPTS * RETRY_DELAY_MS);

    expect(result.current.progress).toEqual({ stage: "failed", reason: "error" });
    expect(result.current.recovery).toMatchObject({ phase: "interrupted" });
  });
});
