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
import { jsonResponse, mockApi } from "../test/session";

const ID = "99999999-9999-9999-9999-999999999999";
const NEW_ID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa";
const EVENTS_URL = `/api/investigations/${ID}/events`;
const PROBE_URL = `/api/demo/sse-replay/${ID}`;
const TOUR_PATH = `/investigations/${ID}?tour=sse-replay`;
const RUNNING_EVENT = { status: "running", updated_at: "2026-11-25T10:00:30Z" };

const INVESTIGATION: InvestigationDetail = {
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

function evidence(n: number, summary: string): EvidenceReference {
  return {
    id: `e000000${n}-0000-0000-0000-000000000000`,
    source: "mcp:get_service_incidents",
    outcome: "observed",
    summary,
    observed_at: `2026-11-25T10:0${n}:00Z`,
  };
}

const RECEIVED = evidence(1, "Received before the interruption.");

/** Any fragment of the test evidence IDs, which the demonstration never shows visitors. */
const EVIDENCE_ID = /e000000\d/;

/** The workflow's own record that it verified the customer; not a diagnostic tool's evidence. */
const CONTEXT_VERIFIED: EvidenceReference = {
  id: "e0000000-0000-0000-0000-000000000000",
  source: "investigation",
  outcome: null,
  summary: "Investigation context verified against the assigned customer.",
  observed_at: null,
};
const MISSED = evidence(2, "Stored while the browser was disconnected.");
const LIVE = evidence(3, "Received live after the replay.");

interface Api {
  access: () => Response;
  status: InvestigationStatus;
  probe: () => Response | Promise<Response>;
  create: () => Response;
}

function serve(overrides: Partial<Api> = {}) {
  const api: Api = {
    access: () => jsonResponse({ status: "available" }),
    status: "running",
    probe: () => probeResponse(1),
    create: () =>
      jsonResponse({ id: NEW_ID, customer_reference: "CUST-2010", status: "pending" }, 201),
    ...overrides,
  };
  const fetchMock = mockApi(undefined, (url, init) => {
    if (url === "/api/demo/access") {
      return api.access();
    }
    if (url === `/api/investigations/${ID}`) {
      return jsonResponse({ ...INVESTIGATION, status: api.status });
    }
    if (url === "/api/investigations" && init.method === "POST") {
      return api.create();
    }
    if (url.startsWith(`${PROBE_URL}?`)) {
      return api.probe();
    }
    return jsonResponse({}, 404);
  });
  return { api, fetchMock };
}

function probeResponse(evidenceAfter: number, status: InvestigationStatus = "running") {
  return jsonResponse({
    investigation_id: ID,
    investigation_status: status,
    evidence_after: evidenceAfter,
  });
}

function probes(fetchMock: ReturnType<typeof mockApi>) {
  return fetchMock.mock.calls.filter(([url]) => url.startsWith(PROBE_URL));
}

/** Opens the page, connects its event stream, and streams `items`. */
async function open(path: string, items: EvidenceReference[] = [RECEIVED]) {
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  render(<RouterProvider router={router} />);
  await screen.findByRole("heading", { level: 1, name: INVESTIGATION.problem_description });
  await waitFor(() => expect(FakeEventSource.instances).not.toHaveLength(0));
  const source = FakeEventSource.latest();
  act(() => source.open());
  for (const item of items) {
    act(() => source.emit("evidence", item, item.id));
  }
  return router;
}

function tour() {
  return screen.getByRole("dialog", { name: /^SSE reconnection tour/ });
}

function connectionStatus() {
  return within(tour()).getByRole("status", { name: "Connection status" });
}

/** The desktop activity panel; the mobile disclosure renders the same content. */
function activityPanel() {
  return within(screen.getByRole("complementary", { name: "Activity" }));
}

async function resumedStream() {
  await waitFor(() => expect(FakeEventSource.latest().url).toContain("?last_event_id="));
  return FakeEventSource.latest();
}

async function goToStep(title: string) {
  await waitFor(() => expect(within(tour()).getByRole("button", { name: "Next" })).toBeEnabled());
  await userEvent.click(within(tour()).getByRole("button", { name: "Next" }));
  return screen.findByRole("dialog", { name: `SSE reconnection tour: ${title}` });
}

describe("SSE Reconnection demonstration on the investigation page", () => {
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

  it("interrupts the stream, keeps the evidence, then verifies the replay of what was missed", async () => {
    let answer: (response: Response) => void = () => {};
    serve({ probe: () => new Promise<Response>((resolve) => (answer = resolve)) });
    await open(TOUR_PATH);
    const first = FakeEventSource.latest();

    await waitFor(() => expect(connectionStatus()).toHaveTextContent("Connection interrupted"));
    expect(first.readyState).toBe(FakeEventSource.CLOSED);
    expect(connectionStatus()).toHaveTextContent("Evidence received so far stays in Activity");
    expect(connectionStatus()).not.toHaveTextContent(EVIDENCE_ID);
    expect(activityPanel().getByText("Live connection interrupted")).toBeInTheDocument();
    expect(activityPanel().getByText(RECEIVED.summary)).toBeInTheDocument();
    await goToStep("Interrupting the connection");
    expect(tour()).toHaveTextContent(
      "Previously received evidence remains visible in Activity, while the investigation continues running on the server.",
    );
    expect(tour()).not.toHaveTextContent(EVIDENCE_ID);

    await act(async () => answer(probeResponse(1)));
    const resumed = await resumedStream();
    expect(resumed.url).toBe(`${EVENTS_URL}?last_event_id=${RECEIVED.id}`);
    expect(connectionStatus()).toHaveTextContent("Server confirmed 1 missed evidence event");
    act(() => {
      resumed.open();
      resumed.emit("evidence", MISSED, MISSED.id);
      resumed.emit("status", RUNNING_EVENT);
      resumed.emit("evidence", LIVE, LIVE.id);
    });

    await waitFor(() => expect(connectionStatus()).toHaveTextContent("Missed evidence recovered"));
    expect(connectionStatus()).toHaveTextContent("Server confirmed 1 missed evidence event");
    expect(connectionStatus()).toHaveTextContent(
      "1 evidence event recovered · marked “Recovered after reconnecting” in Activity",
    );
    expect(connectionStatus()).not.toHaveTextContent(EVIDENCE_ID);
    const step = await goToStep("Recovering missed evidence");
    expect(step).toHaveTextContent(
      "The server replayed the evidence missed during the disconnection.",
    );
    expect(step).toHaveTextContent(
      "Recovered evidence is marked “Recovered after reconnecting” in Activity.",
    );
    expect(step).not.toHaveTextContent(EVIDENCE_ID);
    expect(within(step).getByRole("link", { name: "Back to Demo mode" })).toBeInTheDocument();
    // Each evidence once, in order; only the replayed one is marked as recovered.
    const entries = activityPanel()
      .getAllByRole("listitem")
      .map((item) => item.textContent ?? "");
    const shown = entries.filter((text) => text.includes("Evidence collected"));
    expect(shown).toHaveLength(3);
    expect(shown.map((text) => text.includes("Recovered after reconnecting"))).toEqual([
      false,
      true,
      false,
    ]);
    expect(activityPanel().queryByText("Live connection interrupted")).not.toBeInTheDocument();
  });

  it("interrupts only once a diagnostic tool's evidence follows the customer verification", async () => {
    const { fetchMock } = serve({ probe: () => new Promise<Response>(() => {}) });
    await open(TOUR_PATH, [CONTEXT_VERIFIED]);
    await waitFor(() => expect(connectionStatus()).toHaveTextContent("Waiting to interrupt"));
    await act(() => new Promise<void>((resolve) => setTimeout(resolve, 50)));
    expect(FakeEventSource.latest().readyState).toBe(FakeEventSource.OPEN);
    expect(probes(fetchMock)).toHaveLength(0);

    act(() => FakeEventSource.latest().emit("evidence", RECEIVED, RECEIVED.id));

    await waitFor(() => expect(connectionStatus()).toHaveTextContent("Connection interrupted"));
    expect(FakeEventSource.latest().readyState).toBe(FakeEventSource.CLOSED);
    await waitFor(() => expect(probes(fetchMock)).toHaveLength(1));
    expect(probes(fetchMock)[0][0]).toContain(`after=${RECEIVED.id}`);
  });

  /** Opens the tour page, lets it interrupt after RECEIVED, and returns the resumed stream. */
  async function interruptAndResume(probe: () => Response) {
    const served = serve({ probe });
    const router = await open(TOUR_PATH);
    const resumed = await resumedStream();
    return { ...served, router, resumed };
  }

  it("does not report recovery when less evidence arrives than the server confirmed", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const { resumed } = await interruptAndResume(() => probeResponse(2));

    act(() => {
      resumed.open();
      resumed.emit("evidence", MISSED, MISSED.id);
      // Invalid data: ignored by the page, so it never counts as recovered.
      resumed.emit("evidence", { id: "e0000009-0000-0000-0000-000000000000" }, "e0000009");
      resumed.emit("status", RUNNING_EVENT);
    });

    await waitFor(() => expect(connectionStatus()).toHaveTextContent("Recovery not verified"));
    expect(connectionStatus()).toHaveTextContent(
      "Server confirmed 2 · received 1 after reconnecting",
    );
    expect(connectionStatus().className).not.toContain("success");
    expect(activityPanel().getByText(MISSED.summary)).toBeInTheDocument();
    expect(activityPanel().queryByText("Recovered after reconnecting")).not.toBeInTheDocument();
    await goToStep("Interrupting the connection");
    const step = await goToStep("Recovering missed evidence");
    expect(step).toHaveTextContent("so recovery was not verified");
    expect(within(step).getByRole("button", { name: "Try again" })).toBeInTheDocument();

    // The investigation then finishes: the stream ends, which says nothing about recovery.
    const completed = { ...RUNNING_EVENT, status: "completed" };
    act(() => {
      resumed.emit("status", completed);
      resumed.emit("end", completed);
    });

    await waitFor(() =>
      expect(connectionStatus()).toHaveTextContent("The investigation has finished"),
    );
    expect(connectionStatus()).toHaveTextContent("Recovery not verified");
    expect(tour()).toHaveTextContent("so recovery was not verified");
    expect(tour()).toHaveTextContent("The investigation has since finished.");
    expect(tour()).not.toHaveTextContent(/all (its|the) evidence/i);
    expect(tour()).not.toHaveTextContent(/restored|recovered/i);
    expect(activityPanel().queryByText("Recovered after reconnecting")).not.toBeInTheDocument();
  });

  it("does not report recovery of evidence the server had not confirmed as missed", async () => {
    const { resumed } = await interruptAndResume(() => probeResponse(0, "completed"));

    act(() => {
      resumed.open();
      resumed.emit("evidence", MISSED, MISSED.id);
      resumed.emit("status", RUNNING_EVENT);
    });

    await waitFor(() => expect(connectionStatus()).toHaveTextContent("Recovery not verified"));
    expect(activityPanel().queryByText("Recovered after reconnecting")).not.toBeInTheDocument();
  });

  it("describes the connection as it is now, and clears recovered marks when dismissed", async () => {
    const { resumed, router } = await interruptAndResume(() => probeResponse(1));
    act(() => {
      resumed.open();
      resumed.emit("evidence", MISSED, MISSED.id);
      resumed.emit("status", RUNNING_EVENT);
    });
    await waitFor(() => expect(connectionStatus()).toHaveTextContent("Missed evidence recovered"));
    expect(connectionStatus()).toHaveTextContent("Live connection restored");
    expect(activityPanel().getByText("Recovered after reconnecting")).toBeInTheDocument();

    act(() => resumed.disconnect());

    expect(connectionStatus()).toHaveTextContent(
      "Connection lost again; the browser is reconnecting…",
    );
    expect(connectionStatus()).not.toHaveTextContent("Live connection restored");
    await goToStep("Interrupting the connection");
    const step = await goToStep("Recovering missed evidence");
    expect(step).toHaveTextContent("The connection is not live; the browser is reconnecting");
    expect(step).not.toHaveTextContent("The live connection is restored");

    await userEvent.click(within(step).getByRole("button", { name: "Close tour" }));

    expect(router.state.location.search).toBe("");
    expect(activityPanel().getByText(MISSED.summary)).toBeInTheDocument();
    expect(activityPanel().queryByText("Recovered after reconnecting")).not.toBeInTheDocument();
  });

  it("never claims a restored connection after a failed probe, nor recovery after catching up", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const { resumed } = await interruptAndResume(() =>
      jsonResponse({ detail: "Investigation not found." }, 404),
    );
    await goToStep("Interrupting the connection");
    const step = await goToStep("Recovering missed evidence");

    // The replacement stream is still connecting.
    await waitFor(() => expect(connectionStatus()).toHaveTextContent("Demonstration stopped"));
    expect(connectionStatus()).toHaveTextContent("Reconnecting to live updates…");
    expect(connectionStatus()).not.toHaveTextContent(/restored/i);
    expect(step).not.toHaveTextContent(/restored/i);

    // It then stops.
    act(() => resumed.fail());

    await waitFor(() => expect(connectionStatus()).toHaveTextContent("Live updates stopped"));
    expect(connectionStatus()).not.toHaveTextContent(/restored/i);
    expect(tour()).toHaveTextContent("Live updates have stopped");
    expect(tour()).not.toHaveTextContent(/restored/i);

    // Reconnecting from Activity catches up from the start; nothing is marked as recovered.
    await userEvent.click(activityPanel().getByRole("button", { name: "Reconnect" }));
    const fallback = FakeEventSource.latest();
    expect(fallback.url).toBe(EVENTS_URL);
    act(() => {
      fallback.open();
      fallback.emit("evidence", RECEIVED, RECEIVED.id);
      fallback.emit("evidence", MISSED, MISSED.id);
      fallback.emit("status", RUNNING_EVENT);
    });

    expect(activityPanel().getByText(MISSED.summary)).toBeInTheDocument();
    expect(activityPanel().queryByText("Recovered after reconnecting")).not.toBeInTheDocument();
    expect(connectionStatus()).toHaveTextContent("Demonstration stopped");
    expect(connectionStatus()).not.toHaveTextContent(/recovered/i);
  });

  it("marks nothing as recovered when the stream resumes after a failed probe", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const { resumed } = await interruptAndResume(() =>
      jsonResponse({ detail: "Investigation not found." }, 404),
    );
    expect(resumed.url).toBe(`${EVENTS_URL}?last_event_id=${RECEIVED.id}`);
    await waitFor(() => expect(connectionStatus()).toHaveTextContent("Demonstration stopped"));

    // The first resume succeeds: it sends the evidence stored meanwhile, then its first status.
    act(() => {
      resumed.open();
      resumed.emit("evidence", MISSED, MISSED.id);
      resumed.emit("status", RUNNING_EVENT);
    });

    expect(activityPanel().getByText(MISSED.summary)).toBeInTheDocument();
    expect(connectionStatus()).toHaveTextContent("Live connection restored");
    expect(connectionStatus()).toHaveTextContent("Demonstration stopped");
    expect(connectionStatus()).not.toHaveTextContent(/recovered/i);
    expect(activityPanel().queryByText("Recovered after reconnecting")).not.toBeInTheDocument();
  });

  it("restores the stream when the tour is dismissed during the interruption", async () => {
    let answer: (response: Response) => void = () => {};
    const { fetchMock } = serve({
      probe: () => new Promise<Response>((resolve) => (answer = resolve)),
    });
    const router = await open(TOUR_PATH);
    await waitFor(() => expect(connectionStatus()).toHaveTextContent("Connection interrupted"));

    await userEvent.click(within(tour()).getByRole("button", { name: "Close tour" }));

    expect(router.state.location.search).toBe("");
    const resumed = await resumedStream();
    expect(resumed.url).toBe(`${EVENTS_URL}?last_event_id=${RECEIVED.id}`);
    // A late answer to the abandoned probe changes nothing.
    await act(async () => answer(probeResponse(1)));
    act(() => {
      resumed.open();
      resumed.emit("evidence", MISSED, MISSED.id);
      resumed.emit("status", RUNNING_EVENT);
    });
    expect(activityPanel().getByText(MISSED.summary)).toBeInTheDocument();
    expect(activityPanel().queryByText("Live connection interrupted")).not.toBeInTheDocument();
    expect(FakeEventSource.instances).toHaveLength(2);
    expect(probes(fetchMock)).toHaveLength(1);
  });

  it("offers to try again when nothing was missed on an unfinished investigation", async () => {
    const { fetchMock } = serve({ probe: () => probeResponse(0, "completed") });
    await open(TOUR_PATH);
    const resumed = await resumedStream();

    act(() => {
      resumed.open();
      resumed.emit("status", RUNNING_EVENT);
    });

    await waitFor(() => expect(connectionStatus()).toHaveTextContent("No missed evidence"));
    expect(connectionStatus()).toHaveTextContent(
      "The investigation finished without storing more evidence",
    );
    expect(connectionStatus().className).not.toContain("success");
    await goToStep("Interrupting the connection");
    const step = await goToStep("Recovering missed evidence");
    expect(step).toHaveTextContent("Recovery of missed evidence was not demonstrated this time.");

    await userEvent.click(within(step).getByRole("button", { name: "Try again" }));

    // The live stream already has tool evidence, so the new run interrupts it again at once.
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(3));
    expect(FakeEventSource.instances[1].readyState).toBe(FakeEventSource.CLOSED);
    await waitFor(() => expect(probes(fetchMock)).toHaveLength(2));
  });

  it("starts a new investigation when the finished one cannot demonstrate a replay", async () => {
    const { fetchMock } = serve({ status: "completed" });
    const router = await open(TOUR_PATH);
    act(() => {
      FakeEventSource.latest().emit("status", { ...RUNNING_EVENT, status: "completed" });
    });
    await waitFor(() => expect(connectionStatus()).toHaveTextContent("Not demonstrated"));
    const step = await goToStep("Interrupting the connection");

    await userEvent.click(within(step).getByRole("button", { name: "Start a new investigation" }));

    await waitFor(() => expect(router.state.location.pathname).toBe(`/investigations/${NEW_ID}`));
    expect(router.state.location.search).toBe("?tour=sse-replay");
    expect(
      fetchMock.mock.calls.filter(
        ([url, init]) => url === "/api/investigations" && init?.method === "POST",
      ),
    ).toHaveLength(1);
    expect(probes(fetchMock)).toHaveLength(0);
  });

  it("explains a failed start of a new investigation", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    serve({ status: "completed", create: () => jsonResponse({ detail: "boom" }, 500) });
    const router = await open(TOUR_PATH, []);
    act(() => {
      FakeEventSource.latest().emit("status", { ...RUNNING_EVENT, status: "completed" });
    });
    await waitFor(() => expect(connectionStatus()).toHaveTextContent("Not demonstrated"));
    const step = await goToStep("Interrupting the connection");

    await userEvent.click(within(step).getByRole("button", { name: "Start a new investigation" }));

    await waitFor(() =>
      expect(tour()).toHaveTextContent(
        "The investigation could not be started. Try again in a moment.",
      ),
    );
    expect(router.state.location.pathname).toBe(`/investigations/${ID}`);
  });

  it("is not shown, and never interrupts, without Demo Mode access", async () => {
    const { fetchMock } = serve({
      access: () => jsonResponse({ detail: "Demo Mode requires a demo operator." }, 403),
    });
    await open(TOUR_PATH);
    await act(() => new Promise<void>((resolve) => setTimeout(resolve, 50)));

    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(FakeEventSource.instances).toHaveLength(1);
    expect(FakeEventSource.latest().readyState).toBe(FakeEventSource.OPEN);
    expect(probes(fetchMock)).toHaveLength(0);
  });

  it("never interrupts an ordinary investigation page", async () => {
    const { fetchMock } = serve();
    await open(`/investigations/${ID}`, [RECEIVED, MISSED]);
    await act(() => new Promise<void>((resolve) => setTimeout(resolve, 50)));

    expect(FakeEventSource.instances).toHaveLength(1);
    expect(FakeEventSource.latest().url).toBe(EVENTS_URL);
    expect(FakeEventSource.latest().readyState).toBe(FakeEventSource.OPEN);
    expect(probes(fetchMock)).toHaveLength(0);
    expect(activityPanel().queryByText("Recovered after reconnecting")).not.toBeInTheDocument();
  });
});
