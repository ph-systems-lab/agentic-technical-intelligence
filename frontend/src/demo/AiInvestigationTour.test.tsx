import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Diagnosis, InvestigationDetail } from "../investigations/investigations";
import { routes } from "../routes";
import { FakeEventSource } from "../test/eventSource";
import { jsonResponse, mockApi } from "../test/session";

const ID = "55555555-5555-5555-5555-555555555555";
const DETAIL_URL = `/api/investigations/${ID}`;
const TOUR_PATH = `/investigations/${ID}?tour=ai-investigation`;

const EVIDENCE = {
  id: "e0000000-0000-0000-0000-000000000001",
  source: "mcp:get_service_incidents",
  outcome: "observed",
  summary: "1 ongoing incident affecting dashboards and the API.",
  observed_at: "2026-11-25T10:01:00Z",
} as const;

/** The workflow's own record that it verified the customer; not a diagnostic tool's evidence. */
const CONTEXT_VERIFIED = {
  id: "e0000000-0000-0000-0000-000000000000",
  source: "investigation",
  outcome: null,
  summary: "Investigation context verified against the assigned customer.",
  observed_at: "2026-11-25T10:00:30Z",
} as const;

const DIAGNOSIS: Diagnosis = {
  confidence: "moderate",
  confidence_label: "Moderate",
  root_cause: {
    statement: "An ongoing incident causes dashboard query timeouts.",
    evidence_ids: [EVIDENCE.id],
  },
  verified_facts: [],
  hypotheses: [],
  limitations: ["Client-side logs were not available."],
  next_steps: ["Share the incident status with the customer."],
  escalation: { recommended: false, reason: null },
  supporting_evidence: [EVIDENCE],
  created_at: "2026-11-25T10:02:00Z",
};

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
const COMPLETED: InvestigationDetail = {
  ...RUNNING,
  status: "completed",
  diagnosis: DIAGNOSIS,
  updated_at: "2026-11-25T10:02:00Z",
};
const FAILED: InvestigationDetail = {
  ...RUNNING,
  status: "failed",
  updated_at: COMPLETED.updated_at,
};

type Answer = () => Response | Promise<Response>;

const available: Answer = () => jsonResponse({ status: "available" });

/**
 * Serves the investigation as `api.detail` and every Demo Mode access check with the next of
 * `api.access`, the last one repeating. Both can be changed while a test runs.
 */
function serve(detail: InvestigationDetail, access: Answer[] = [available]) {
  const api = { detail, access: [...access] };
  const fetchMock = mockApi(undefined, (url) => {
    if (url === "/api/demo/access") {
      return (api.access.length > 1 ? api.access.shift()! : api.access[0])();
    }
    if (url === DETAIL_URL) {
      return jsonResponse(api.detail);
    }
    return jsonResponse({}, 404);
  });
  return { api, fetchMock };
}

function renderAt(path: string) {
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  render(<RouterProvider router={router} />);
  return router;
}

async function pageLoaded() {
  return screen.findByRole("heading", { level: 1, name: RUNNING.problem_description });
}

function tour() {
  return screen.getByRole("dialog", { name: /^AI investigation tour/ });
}

function next() {
  return userEvent.click(within(tour()).getByRole("button", { name: "Next" }));
}

/** Waits for the page to open the investigation's event stream, then connects it. */
async function openStream() {
  await waitFor(() => expect(FakeEventSource.instances).not.toHaveLength(0));
  const source = FakeEventSource.latest();
  act(() => source.open());
  return source;
}

function endStream(source: FakeEventSource, detail: InvestigationDetail) {
  act(() => source.emit("end", { status: detail.status, updated_at: detail.updated_at }));
}

function accessChecks(fetchMock: ReturnType<typeof mockApi>) {
  return fetchMock.mock.calls.filter(([url]) => url === "/api/demo/access").length;
}

describe("AI investigation tour", () => {
  beforeEach(() => {
    // jsdom implements no layout; treat elements as visible unless they are inside `hidden`.
    Element.prototype.checkVisibility = function (this: Element) {
      return this.closest("[hidden]") === null;
    };
  });

  afterEach(() => {
    delete (Element.prototype as Partial<Element>).checkVisibility;
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it.each([
    [
      "an ordinary engineer",
      () => jsonResponse({ detail: "Demo Mode requires a demo operator." }, 403),
    ],
    ["a disabled environment", () => jsonResponse({ detail: "Not Found" }, 404)],
    ["a failed check", () => jsonResponse({ detail: "boom" }, 500)],
    ["a pending check", () => new Promise<Response>(() => {})],
  ])("is not shown for %s, who still sees the investigation", async (_case, access) => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    serve(COMPLETED, [access]);
    renderAt(TOUR_PATH);

    await pageLoaded();
    await openStream();

    expect(await screen.findByRole("region", { name: "Diagnosis" })).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("checks access again when the tour is requested, ignoring an earlier result", async () => {
    let revoke: (response: Response) => void = () => {};
    const { fetchMock } = serve(RUNNING, [
      available,
      () => new Promise<Response>((resolve) => (revoke = resolve)),
    ]);
    const router = renderAt(`/investigations/${ID}`);
    await pageLoaded();
    await waitFor(() => expect(accessChecks(fetchMock)).toBe(1));

    await act(() => router.navigate(TOUR_PATH));

    await waitFor(() => expect(accessChecks(fetchMock)).toBe(2));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    await act(async () =>
      revoke(jsonResponse({ detail: "Demo Mode requires a demo operator." }, 403)),
    );
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 1 })).toBeInTheDocument();
  });

  it("checks access again when the requested tour changes on the same page", async () => {
    let deny: (response: Response) => void = () => {};
    const { fetchMock } = serve(COMPLETED, [
      available,
      () => new Promise<Response>((resolve) => (deny = resolve)),
    ]);
    const router = renderAt(`/investigations/${ID}?tour=something-else`);
    await pageLoaded();
    await waitFor(() => expect(accessChecks(fetchMock)).toBe(1));

    await act(() => router.navigate(TOUR_PATH));

    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    await waitFor(() => expect(accessChecks(fetchMock)).toBe(2));
    await act(async () =>
      deny(jsonResponse({ detail: "Demo Mode requires a demo operator." }, 403)),
    );
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("leaves an ordinary investigation without the tour or extra demo requests", async () => {
    const { fetchMock } = serve(COMPLETED);
    renderAt(`/investigations/${ID}`);

    await pageLoaded();
    await openStream();

    expect(await screen.findByRole("region", { name: "Diagnosis" })).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(accessChecks(fetchMock)).toBe(1);
  });

  it("ignores another tour name", async () => {
    serve(COMPLETED);
    renderAt(`/investigations/${ID}?tour=something-else`);

    await pageLoaded();

    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("follows a running investigation through its four steps as it completes", async () => {
    const { api } = serve(RUNNING);
    const router = renderAt(TOUR_PATH);
    await pageLoaded();
    const source = await openStream();

    // Activity: available at once, on both the side panel and the responsive disclosure.
    expect(
      await screen.findByRole("dialog", { name: "AI investigation tour: A real investigation" }),
    );
    expect(tour()).toHaveTextContent("1 of 4");
    expect(tour()).toHaveTextContent("A worker is running the investigation now.");
    expect(document.querySelectorAll('[data-tour="activity"]')).toHaveLength(2);
    expect(screen.getByTestId("tour-highlight")).toBeInTheDocument();
    await next();

    // Evidence collection waits for real evidence.
    expect(tour()).toHaveAccessibleName("AI investigation tour: Evidence collection");
    expect(tour()).toHaveTextContent("The agent is working.");
    expect(within(tour()).getByRole("button", { name: "Next" })).toBeDisabled();
    // The customer verification is a security check, not diagnostic evidence.
    act(() => source.emit("evidence", CONTEXT_VERIFIED, CONTEXT_VERIFIED.id));
    expect(tour()).toHaveTextContent("The agent is working.");
    expect(within(tour()).getByRole("button", { name: "Next" })).toBeDisabled();
    act(() => source.emit("evidence", EVIDENCE, EVIDENCE.id));
    expect(tour()).toHaveTextContent(
      "So far, 1 piece of evidence was stored from: Service incidents.",
    );
    await next();

    // Diagnosis waits for the investigation to complete and its diagnosis to load.
    expect(tour()).toHaveAccessibleName(
      "AI investigation tour: Diagnosis, confidence, and limitations",
    );
    expect(within(tour()).getByRole("button", { name: "Next" })).toBeDisabled();
    api.detail = COMPLETED;
    endStream(source, COMPLETED);
    await waitFor(() => expect(tour()).toHaveTextContent("Confidence: Moderate."));
    expect(tour()).toHaveTextContent(
      "Check the supporting evidence to assess whether the diagnosis is justified.",
    );
    expect(tour()).not.toHaveTextContent(/validation|passed/);
    expect(tour()).toHaveTextContent(
      "1 limitation explains what the evidence could not establish.",
    );
    expect(tour()).not.toHaveTextContent("did not establish a root cause");
    expect(tour()).not.toHaveTextContent("Escalation is recommended");
    await next();

    // Findings & Evidence: the last step, with the way back to Demo Mode.
    expect(tour()).toHaveAccessibleName(
      "AI investigation tour: Inspect and challenge the conclusions",
    );
    expect(tour()).toHaveTextContent("4 of 4");
    expect(within(tour()).queryByRole("button", { name: "Skip tour" })).not.toBeInTheDocument();
    expect(within(tour()).getByRole("link", { name: "Back to Demo mode" })).toHaveAttribute(
      "href",
      "/demo",
    );
    await userEvent.click(within(tour()).getByRole("button", { name: "Finish" }));

    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(router.state.location.pathname).toBe(`/investigations/${ID}`);
    expect(router.state.location.search).toBe("");
  });

  it("is ready at once for an investigation that completed before the tour started", async () => {
    serve(COMPLETED);
    renderAt(TOUR_PATH);
    await pageLoaded();
    const source = await openStream();
    act(() => source.emit("evidence", EVIDENCE, EVIDENCE.id));
    endStream(source, COMPLETED);

    expect(await screen.findByRole("dialog")).toHaveTextContent("has finished");
    await next();
    expect(tour()).toHaveTextContent("1 piece of evidence was stored");
    await next();
    expect(tour()).toHaveTextContent("Confidence: Moderate.");
    await next();
    expect(within(tour()).getByRole("link", { name: "Back to Demo mode" })).toBeInTheDocument();
  });

  it("presents an inconclusive diagnosis that recommends escalation", async () => {
    const unavailable = {
      id: "e0000000-0000-0000-0000-000000000002",
      source: "mcp:get_import_diagnostics",
      outcome: "unavailable",
      summary: "Import diagnostics were unavailable.",
      observed_at: "2026-11-25T10:01:30Z",
    } as const;
    const inconclusive: InvestigationDetail = {
      ...COMPLETED,
      diagnosis: {
        ...DIAGNOSIS,
        confidence: "insufficient_evidence",
        confidence_label: "Insufficient evidence",
        root_cause: null,
        limitations: ["Import diagnostics were unavailable.", "No outage was observed."],
        escalation: { recommended: true, reason: "The import source needs review." },
      },
    };
    serve(inconclusive);
    renderAt(TOUR_PATH);
    await pageLoaded();
    const source = await openStream();
    act(() => source.emit("evidence", EVIDENCE, EVIDENCE.id));
    act(() => source.emit("evidence", unavailable, unavailable.id));
    endStream(source, inconclusive);

    await screen.findByRole("dialog");
    await next();
    expect(tour()).toHaveTextContent(
      "So far, 2 pieces of evidence were stored from: Service incidents, Import diagnostics. 1 source was unavailable; that is recorded as a limitation, not a finding.",
    );
    await next();
    expect(tour()).toHaveTextContent("The evidence did not establish a root cause.");
    expect(tour()).toHaveTextContent("Confidence: Insufficient evidence.");
    expect(tour()).toHaveTextContent(
      "2 limitations explain what the evidence could not establish.",
    );
    expect(tour()).toHaveTextContent("Escalation is recommended;");
  });

  it("explains a failed investigation without implying a diagnosis", async () => {
    const { api } = serve(RUNNING);
    renderAt(TOUR_PATH);
    await pageLoaded();
    const source = await openStream();
    await screen.findByRole("dialog");
    await next();

    api.detail = FAILED;
    endStream(source, FAILED);

    await waitFor(() =>
      expect(tour()).toHaveTextContent(
        "The investigation stopped before storing any diagnostic evidence.",
      ),
    );
    await next();
    expect(tour()).toHaveTextContent(
      "The investigation failed before producing a diagnosis, so there is no outcome, confidence, or limitations to review.",
    );
    expect(tour()).not.toHaveTextContent("Confidence:");
    expect(tour()).not.toHaveTextContent("Check the supporting evidence");
    await next();
    expect(tour()).toHaveAccessibleName("AI investigation tour: Inspect collected evidence");
    expect(tour()).toHaveTextContent("There are no findings to inspect.");
    expect(within(tour()).getByRole("link", { name: "Back to Demo mode" })).toBeInTheDocument();
  });

  it("explains interrupted live updates and keeps Reconnect working", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    serve(RUNNING);
    renderAt(TOUR_PATH);
    await pageLoaded();
    const source = await openStream();
    await screen.findByRole("dialog");
    await next();

    act(() => source.disconnect());
    expect(tour()).toHaveTextContent("The live connection was interrupted.");

    act(() => source.fail());
    await waitFor(() => expect(tour()).toHaveTextContent("Live updates stopped."));
    const streams = FakeEventSource.instances.length;
    await userEvent.click(screen.getAllByRole("button", { name: "Reconnect" })[0]);

    expect(FakeEventSource.instances.length).toBe(streams + 1);
    expect(tour()).toHaveAccessibleName("AI investigation tour: Evidence collection");
  });

  it.each(["Skip tour", "Close tour"])(
    "ends with %s, removing only its URL parameter and leaving the investigation running",
    async (name) => {
      const { fetchMock } = serve(RUNNING);
      const router = renderAt(`/investigations/${ID}?keep=1&tour=ai-investigation`);
      await pageLoaded();
      const source = await openStream();
      await screen.findByRole("dialog");
      await userEvent.click(screen.getByRole("tab", { name: "Findings & Evidence" }));

      await userEvent.click(within(tour()).getByRole("button", { name }));

      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
      expect(router.state.location.search).toBe("?keep=1");
      expect(screen.getByRole("tab", { name: "Findings & Evidence" })).toHaveAttribute(
        "aria-selected",
        "true",
      );
      expect(source.readyState).toBe(FakeEventSource.OPEN);
      const writes = fetchMock.mock.calls.filter(([, init]) => (init?.method ?? "GET") !== "GET");
      expect(writes).toHaveLength(0);
      act(() => source.emit("evidence", EVIDENCE, EVIDENCE.id));
      expect(await screen.findAllByText(EVIDENCE.summary)).not.toHaveLength(0);
    },
  );

  it("keeps the evidence fragment, tab, disclosure, and focus when dismissed", async () => {
    serve(COMPLETED);
    const router = renderAt(`${TOUR_PATH}#evidence-${EVIDENCE.id}`);
    await pageLoaded();
    await openStream();
    await screen.findByRole("dialog");
    const row = document.getElementById(`evidence-${EVIDENCE.id}`) as HTMLDetailsElement;
    await waitFor(() => expect(row.open).toBe(true));

    // The engineer collapses the linked evidence and moves on to another control.
    row.open = false;
    const tab = screen.getByRole("tab", { name: "Findings & Evidence" });
    act(() => tab.focus());
    await userEvent.keyboard("{Escape}");

    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(router.state.location.search).toBe("");
    expect(router.state.location.hash).toBe(`#evidence-${EVIDENCE.id}`);
    expect(tab).toHaveAttribute("aria-selected", "true");
    expect(row.open).toBe(false);
    expect(tab).toHaveFocus();
  });
});
