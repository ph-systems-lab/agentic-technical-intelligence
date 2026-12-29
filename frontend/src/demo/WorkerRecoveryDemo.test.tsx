import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
  EvidenceReference,
  InvestigationDetail,
  InvestigationStatus,
} from "../investigations/investigations";
import { routes } from "../routes";
import { FakeEventSource } from "../test/eventSource";
import { ALICE_SESSION, jsonResponse, mockApi } from "../test/session";
import type { RecoveryPhase, WorkerRecovery } from "./workerRecovery";

const ID = "88888888-8888-8888-8888-888888888888";
const RECOVERY_URL = `/api/demo/worker-recovery/${ID}`;
const TOUR_PATH = `/investigations/${ID}?tour=worker-recovery`;

const RUNNING: InvestigationDetail = {
  id: ID,
  customer_reference: "CUST-2003",
  problem_description: "Dashboards time out and the query API returns HTTP 504",
  status: "running",
  diagnosis: null,
  validation_outcome: null,
  customer_access_verified_at: null,
  created_at: "2026-11-25T10:00:00Z",
  updated_at: "2026-11-25T10:00:30Z",
};

const EVIDENCE: EvidenceReference = {
  id: "e0000000-0000-0000-0000-000000000001",
  source: "mcp:get_service_incidents",
  outcome: "observed",
  summary: "1 ongoing incident affecting dashboards and the API.",
  observed_at: "2026-11-25T10:01:00Z",
};

/** A tool that could not be reached: no observation. */
const UNAVAILABLE_TOOL: EvidenceReference = {
  id: "e0000000-0000-0000-0000-000000000002",
  source: "mcp:get_import_diagnostics",
  outcome: "unavailable",
  summary: "Tool get_import_diagnostics was unavailable.",
  observed_at: "2026-11-25T10:00:58Z",
};

/** A lookup that matched no records: still an observation. */
const NO_MATCHES: EvidenceReference = {
  id: "e0000000-0000-0000-0000-000000000003",
  source: "mcp:get_service_incidents",
  outcome: "observed",
  summary: "No service incidents matched.",
  observed_at: "2026-11-25T10:01:02Z",
};

/** The workflow's own record that it verified the customer; not a diagnostic tool's evidence. */
const CONTEXT_VERIFIED: EvidenceReference = {
  id: "e0000000-0000-0000-0000-000000000000",
  source: "investigation",
  outcome: null,
  summary: "Investigation context verified against the assigned customer.",
  observed_at: null,
};

function recovery(phase: RecoveryPhase): WorkerRecovery {
  const interrupted = phase !== "requested" && phase !== "not_interrupted";
  return {
    investigation_id: ID,
    investigation_status: "running",
    phase,
    requested_at: "2026-11-25T10:01:05Z",
    requested_attempt: 1,
    interrupted_at: interrupted ? "2026-11-25T10:01:06Z" : null,
    interrupted_attempt: interrupted ? 1 : null,
    current_attempt: phase === "requested" || phase === "interrupted" ? 1 : 2,
    lease_expires_at: "2026-11-25T10:01:35Z",
  };
}

interface Api {
  access: () => Response;
  status: InvestigationStatus;
  /** The stored recovery, or `null` until an interruption is requested. */
  stored: WorkerRecovery | null;
  interrupt: () => Response;
}

function serve(overrides: Partial<Api> = {}) {
  const api: Api = {
    access: () => jsonResponse({ status: "available" }),
    status: "running",
    stored: null,
    interrupt: () => jsonResponse(recovery("requested"), 202),
    ...overrides,
  };
  const fetchMock = mockApi(undefined, (url, init) => {
    if (url === "/api/demo/access") {
      return api.access();
    }
    if (url === `/api/investigations/${ID}`) {
      return jsonResponse({ ...RUNNING, status: api.status });
    }
    if (url === `${RECOVERY_URL}/interruption` && init.method === "POST") {
      const response = api.interrupt();
      if (response.ok) {
        api.stored = recovery("requested");
      }
      return response;
    }
    if (url === RECOVERY_URL) {
      return api.stored
        ? dated(jsonResponse(api.stored))
        : jsonResponse({ detail: "No interruption was requested." }, 404);
    }
    return jsonResponse({}, 404);
  });
  return { api, fetchMock };
}

/** Adds the server's `Date` header, which the API's responses carry. */
function dated(response: Response): Response {
  response.headers.set("Date", new Date().toUTCString());
  return response;
}

function recoveryRequests(fetchMock: ReturnType<typeof mockApi>) {
  return fetchMock.mock.calls.filter(([url]) => url.startsWith("/api/demo/worker-recovery/"));
}

function interruptions(fetchMock: ReturnType<typeof mockApi>) {
  return recoveryRequests(fetchMock).filter(([, init]) => init?.method === "POST");
}

/** Opens the page, connects its event stream, and streams `evidence`. */
async function open(path: string, evidence: EvidenceReference[] = [EVIDENCE]) {
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  render(<RouterProvider router={router} />);
  await screen.findByRole("heading", { level: 1, name: RUNNING.problem_description });
  await waitFor(() => expect(FakeEventSource.instances).not.toHaveLength(0));
  const source = FakeEventSource.latest();
  act(() => source.open());
  for (const item of evidence) {
    act(() => source.emit("evidence", item, item.id));
  }
  return router;
}

function tour() {
  return screen.getByRole("dialog", { name: /^Worker recovery tour/ });
}

async function findTour(title: string) {
  return screen.findByRole("dialog", { name: `Worker recovery tour: ${title}` });
}

function next() {
  return userEvent.click(within(tour()).getByRole("button", { name: "Next" }));
}

/** Moves to the next step once it is ready. */
async function nextWhenReady(title: string) {
  await waitFor(() => expect(within(tour()).getByRole("button", { name: "Next" })).toBeEnabled());
  await next();
  return findTour(title);
}

describe("Worker Recovery demonstration on the investigation page", () => {
  beforeEach(() => {
    // jsdom implements no layout; treat elements as visible unless they are inside `hidden`.
    Element.prototype.checkVisibility = function (this: Element) {
      return this.closest("[hidden]") === null;
    };
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("does not interrupt after only the customer verification is recorded", async () => {
    const { fetchMock } = serve();
    await open(TOUR_PATH, [CONTEXT_VERIFIED]);
    await findTour("Worker recovery");

    await next();
    const waiting = await findTour("Interrupting the worker");
    await waitFor(() =>
      expect(waiting).toHaveTextContent("Waiting for the agent's first diagnostic tool result."),
    );
    expect(interruptions(fetchMock)).toHaveLength(0);
  });

  it("interrupts after the first diagnostic tool evidence that follows the verification", async () => {
    const { fetchMock } = serve();
    await open(TOUR_PATH, [CONTEXT_VERIFIED]);
    await findTour("Worker recovery");
    await act(() => new Promise<void>((resolve) => setTimeout(resolve, 50)));
    expect(interruptions(fetchMock)).toHaveLength(0);

    act(() => FakeEventSource.latest().emit("evidence", EVIDENCE, EVIDENCE.id));

    await waitFor(() => expect(interruptions(fetchMock)).toHaveLength(1));
  });

  it("does not interrupt after only an unavailable tool result", async () => {
    const { fetchMock } = serve();
    await open(TOUR_PATH, [CONTEXT_VERIFIED, UNAVAILABLE_TOOL]);
    await findTour("Worker recovery");
    await act(() => new Promise<void>((resolve) => setTimeout(resolve, 50)));

    expect(interruptions(fetchMock)).toHaveLength(0);
  });

  it("interrupts after a lookup observed no matching records", async () => {
    const { fetchMock } = serve();

    await open(TOUR_PATH, [CONTEXT_VERIFIED, NO_MATCHES]);

    await waitFor(() => expect(interruptions(fetchMock)).toHaveLength(1));
  });

  it("interrupts after an observed result that follows an unavailable one", async () => {
    const { fetchMock } = serve();
    await open(TOUR_PATH, [CONTEXT_VERIFIED, UNAVAILABLE_TOOL]);
    await findTour("Worker recovery");
    await act(() => new Promise<void>((resolve) => setTimeout(resolve, 50)));
    expect(interruptions(fetchMock)).toHaveLength(0);

    act(() => FakeEventSource.latest().emit("evidence", EVIDENCE, EVIDENCE.id));

    await waitFor(() => expect(interruptions(fetchMock)).toHaveLength(1));
  });

  it("interrupts the worker once, after the stream reports stored evidence", async () => {
    const { fetchMock } = serve();

    await open(TOUR_PATH);

    await waitFor(() => expect(interruptions(fetchMock)).toHaveLength(1));
    const [[, init]] = interruptions(fetchMock);
    expect(new Headers(init?.headers).get("X-CSRF-Token")).toBe(ALICE_SESSION.csrf_token);
  });

  it.each([
    ["without the walkthrough", `/investigations/${ID}`],
    ["with another tour", `/investigations/${ID}?tour=ai-investigation`],
  ])("leaves an investigation opened %s alone", async (_case, path) => {
    const { fetchMock } = serve();

    await open(path);
    await act(() => new Promise<void>((resolve) => setTimeout(resolve, 50)));

    expect(recoveryRequests(fetchMock)).toHaveLength(0);
    expect(screen.queryByRole("dialog", { name: /^Worker recovery tour/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("status", { name: "Recovery status" })).not.toBeInTheDocument();
  });

  it("shows neither the tour nor any request when Demo Mode access is denied", async () => {
    const { fetchMock } = serve({
      access: () => jsonResponse({ detail: "Demo Mode requires a demo operator." }, 403),
    });

    await open(TOUR_PATH);
    await act(() => new Promise<void>((resolve) => setTimeout(resolve, 50)));

    expect(recoveryRequests(fetchMock)).toHaveLength(0);
    expect(screen.queryByRole("dialog", { name: /^Worker recovery tour/ })).not.toBeInTheDocument();
  });

  it("introduces the demonstration on Activity and waits for diagnostic tool evidence", async () => {
    const { fetchMock } = serve();
    await open(TOUR_PATH, []);

    const intro = await findTour("Worker recovery");
    expect(intro).toHaveTextContent("Follow the recovery in real time. Nothing is simulated.");
    expect(within(intro).getByText("1 of 4")).toBeInTheDocument();
    expect(screen.getByTestId("tour-highlight")).toBeInTheDocument();

    await next();
    const waiting = await findTour("Interrupting the worker");
    await waitFor(() =>
      expect(waiting).toHaveTextContent("Waiting for the agent's first diagnostic tool result."),
    );
    expect(within(waiting).getByRole("button", { name: "Next" })).toBeDisabled();
    expect(interruptions(fetchMock)).toHaveLength(0);
  });

  it("shows a requested interruption as waiting for the worker, never as stopped", async () => {
    serve({ stored: recovery("requested") });
    await open(TOUR_PATH);
    await findTour("Worker recovery");

    await next();

    const step = await findTour("Interrupting the worker");
    await waitFor(() =>
      expect(step).toHaveTextContent("Waiting for the worker to acknowledge the interruption…"),
    );
    expect(step).not.toHaveTextContent("acknowledged the interruption of");
    expect(within(step).getByRole("button", { name: "Next" })).toBeDisabled();
  });

  it("never sends a recovery request when the operator moves between steps", async () => {
    const { fetchMock } = serve({ stored: recovery("recovered"), status: "completed" });
    await open(TOUR_PATH);
    await findTour("Worker recovery");
    await waitFor(() => expect(recoveryRequests(fetchMock)).toHaveLength(1));

    await nextWhenReady("Interrupting the worker");
    await nextWhenReady("Reclaiming the job");
    await nextWhenReady("Recovery outcome");

    expect(recoveryRequests(fetchMock)).toHaveLength(1);
    expect(interruptions(fetchMock)).toHaveLength(0);
  });

  it("distinguishes acknowledgment, reclaim, and recovery as the API reports them", async () => {
    serve({ stored: recovery("interrupted") });
    await open(TOUR_PATH);
    await findTour("Worker recovery");

    const acknowledged = await nextWhenReady("Interrupting the worker");
    expect(acknowledged).toHaveTextContent("The worker acknowledged the interruption of attempt 1");
    // Acknowledgment is not reported as a finished stop.
    expect(acknowledged).toHaveTextContent("The attempt then stops cooperatively");
    expect(acknowledged).not.toHaveTextContent(/stopped attempt/);
    await next();
    const reclaim = await findTour("Reclaiming the job");
    expect(reclaim).toHaveTextContent("Waiting for the job's lease to expire");
    expect(reclaim).toHaveTextContent("The lease expires at");
    expect(within(reclaim).getByRole("button", { name: "Next" })).toBeDisabled();
  });

  it("does not claim recovery while the reclaiming attempt is still running", async () => {
    serve({ stored: recovery("reclaimed") });
    await open(TOUR_PATH);
    await findTour("Worker recovery");
    await nextWhenReady("Interrupting the worker");

    const reclaim = await nextWhenReady("Reclaiming the job");
    expect(reclaim).toHaveTextContent("Attempt 2 claimed the job after the lease expired");
    // Checkpoint continuation is described as the mechanism's design, not as observed here.
    expect(reclaim).toHaveTextContent("By design, a reclaimed attempt resumes from");
    expect(reclaim).toHaveTextContent("Recovery is not proven until this attempt finishes");
    await next();
    const result = await findTour("Recovery outcome");
    expect(result).toHaveTextContent("Waiting for attempt 2 to finish the investigation…");
    expect(result).not.toHaveTextContent("Recovered");
  });

  it.each([
    [
      "recovered",
      "completed",
      "Attempt 2 completed the investigation after attempt 1 was interrupted",
    ],
    ["recovery_failed", "failed", "Attempt 2 took over the job, but the investigation failed"],
  ] as const)("reports the %s outcome", async (phase, status, message) => {
    serve({ stored: recovery(phase), status });
    await open(TOUR_PATH);
    await findTour("Worker recovery");
    await nextWhenReady("Interrupting the worker");
    await nextWhenReady("Reclaiming the job");

    const result = await nextWhenReady("Recovery outcome");

    expect(result).toHaveTextContent(message);
    if (phase === "recovery_failed") {
      expect(result).not.toHaveTextContent("Recovered");
    }
    expect(within(result).getByRole("link", { name: "Back to Demo mode" })).toHaveAttribute(
      "href",
      "/demo",
    );
    expect(within(result).getByRole("button", { name: "Finish" })).toBeEnabled();
  });

  it("explains an attempt that ended before acknowledging the interruption", async () => {
    serve({ stored: recovery("not_interrupted"), status: "completed" });
    await open(TOUR_PATH);
    await findTour("Worker recovery");

    const step = await nextWhenReady("Interrupting the worker");
    expect(step).toHaveTextContent("The worker was not interrupted");
    expect(await nextWhenReady("Reclaiming the job")).toHaveTextContent(
      "This step has not been reached.",
    );
    expect(await nextWhenReady("Recovery outcome")).toHaveTextContent(
      "This step has not been reached.",
    );
  });

  it("explains an investigation that ended before it could be interrupted", async () => {
    const { fetchMock } = serve({ status: "completed" });
    await open(TOUR_PATH);
    await findTour("Worker recovery");

    const step = await nextWhenReady("Interrupting the worker");

    expect(step).toHaveTextContent(
      "The investigation ended before the worker could be interrupted",
    );
    expect(interruptions(fetchMock)).toHaveLength(0);
  });

  it("explains a demonstration that is not available for the investigation", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    serve({ interrupt: () => jsonResponse({ detail: "Investigation not found." }, 404) });
    await open(TOUR_PATH);
    await findTour("Worker recovery");

    const step = await nextWhenReady("Interrupting the worker");

    expect(step).toHaveTextContent("Worker recovery is not available for this investigation.");
    expect(within(step).queryByRole("button", { name: /again/ })).not.toBeInTheDocument();
  });

  it.each([
    ["skipping", () => userEvent.click(within(tour()).getByRole("button", { name: "Skip tour" }))],
    ["dismissing", () => userEvent.keyboard("{Escape}")],
  ])(
    "ends on %s without affecting the investigation or the requested interruption",
    async (_case, end) => {
      const { fetchMock } = serve();
      const router = await open(TOUR_PATH);
      await findTour("Worker recovery");
      await waitFor(() => expect(interruptions(fetchMock)).toHaveLength(1));

      await end();

      await waitFor(() =>
        expect(
          screen.queryByRole("dialog", { name: /^Worker recovery tour/ }),
        ).not.toBeInTheDocument(),
      );
      expect(router.state.location.pathname).toBe(`/investigations/${ID}`);
      expect(router.state.location.search).toBe("");
      expect(
        screen.getByRole("heading", { level: 1, name: RUNNING.problem_description }),
      ).toBeInTheDocument();
      // Nothing cancels the interruption; the backend recovers the job on its own.
      expect(
        recoveryRequests(fetchMock).filter(([, init]) => (init?.method ?? "GET") !== "GET"),
      ).toHaveLength(1);
    },
  );
});

function indicator() {
  return within(tour()).queryByRole("status", { name: "Recovery status" });
}

describe("Worker recovery status indicator in the tour", () => {
  beforeEach(() => {
    Element.prototype.checkVisibility = function (this: Element) {
      return this.closest("[hidden]") === null;
    };
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it.each([
    ["requested", "running", "Interruption requested", "text-warning"],
    ["interrupted", "running", "Interruption acknowledged Attempt 1 at ", "text-danger"],
    ["reclaimed", "running", "Recovery in progress Attempt 2 is running", "text-accent"],
    ["recovered", "completed", "Recovered", "text-success"],
    ["recovery_failed", "failed", "Recovery failed", "text-danger"],
    ["not_interrupted", "completed", "Not interrupted", "text-warning"],
  ] as const)("shows the %s phase the API reports", async (phase, status, text, color) => {
    serve({ stored: recovery(phase), status });

    await open(TOUR_PATH);
    await findTour("Worker recovery");

    await waitFor(() => expect(indicator()).toHaveTextContent(text));
    if (phase !== "interrupted") {
      // Nothing else is shown; the acknowledged state adds a lease countdown, tested separately.
      expect(indicator()).toHaveTextContent(new RegExp(`^${text}$`));
    }
    expect(indicator()).toHaveClass(color);
  });

  it("is neutral while waiting for the interruption", async () => {
    serve();

    await open(TOUR_PATH, []);
    await findTour("Worker recovery");

    await waitFor(() => expect(indicator()).toHaveTextContent("Waiting for interruption"));
    expect(indicator()).toHaveClass("text-muted");
  });

  it("says an investigation that ended first was not interrupted", async () => {
    serve({ status: "completed" });

    await open(TOUR_PATH);
    await findTour("Worker recovery");

    await waitFor(() => expect(indicator()).toHaveTextContent("Not interrupted"));
  });

  it("does not report an acknowledged interruption as a finished stop", async () => {
    serve({ stored: recovery("interrupted") });

    await open(TOUR_PATH);
    await findTour("Worker recovery");

    await waitFor(() => expect(indicator()).toHaveTextContent("Interruption acknowledged"));
    expect(indicator()).not.toHaveTextContent(/stopping|stopped|canceled|cancelled/);
  });

  it("follows the API on every step, independently of the step shown", async () => {
    serve({ stored: recovery("reclaimed") });
    await open(TOUR_PATH);
    await findTour("Worker recovery");

    // Still on the first step, which explains nothing about reclaiming.
    await waitFor(() =>
      expect(indicator()).toHaveTextContent("Recovery in progress Attempt 2 is running"),
    );
    const acknowledged = await nextWhenReady("Interrupting the worker");

    expect(within(acknowledged).getByRole("status", { name: "Recovery status" })).toHaveTextContent(
      "Recovery in progress Attempt 2 is running",
    );
  });

  it("leaves a refused or unavailable demonstration to the step's explanation", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    serve({ interrupt: () => jsonResponse({ detail: "Investigation not found." }, 404) });
    await open(TOUR_PATH);
    await findTour("Worker recovery");

    const step = await nextWhenReady("Interrupting the worker");

    expect(step).toHaveTextContent("Worker recovery is not available for this investigation.");
    expect(indicator()).not.toBeInTheDocument();
  });
});

describe("dismissing the tour during the lease countdown", () => {
  beforeEach(() => {
    Element.prototype.checkVisibility = function (this: Element) {
      return this.closest("[hidden]") === null;
    };
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("clears the countdown and stops every recovery request", async () => {
    // Tracks the countdown's one-second intervals; testing-library polls with its own.
    const active = new Set<ReturnType<typeof setInterval>>();
    const setInterval = window.setInterval.bind(window);
    const clearInterval = window.clearInterval.bind(window);
    vi.spyOn(window, "setInterval").mockImplementation(((handler: TimerHandler, ms?: number) => {
      const id = setInterval(handler, ms);
      if (ms === 1000) {
        active.add(id);
      }
      return id;
    }) as typeof window.setInterval);
    vi.spyOn(window, "clearInterval").mockImplementation((id?: number) => {
      active.delete(id as ReturnType<typeof setInterval>);
      clearInterval(id);
    });
    const leaseExpiresAt = new Date(Date.now() + 25_000).toISOString();
    const { fetchMock } = serve({
      stored: { ...recovery("interrupted"), lease_expires_at: leaseExpiresAt },
    });
    await open(TOUR_PATH);
    await findTour("Worker recovery");
    await waitFor(() => expect(indicator()).toHaveTextContent(/Lease expires in \d+s/));
    expect(active.size).toBe(1);

    await userEvent.keyboard("{Escape}");

    await waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: /^Worker recovery tour/ }),
      ).not.toBeInTheDocument(),
    );
    expect(active.size).toBe(0);
    const requests = recoveryRequests(fetchMock).length;
    // Longer than the polling interval: a poll still scheduled would have been sent by now.
    await act(() => new Promise<void>((resolve) => window.setTimeout(resolve, 2_500)));
    expect(recoveryRequests(fetchMock)).toHaveLength(requests);
  });
});
