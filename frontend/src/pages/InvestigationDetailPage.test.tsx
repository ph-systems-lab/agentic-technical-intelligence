import { act, cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Diagnosis, InvestigationDetail } from "../investigations/investigations";
import { routes } from "../routes";
import { FakeEventSource } from "../test/eventSource";
import { jsonResponse, mockApi } from "../test/session";

const ID = "44444444-4444-4444-4444-444444444444";
const DETAIL_URL = `/api/investigations/${ID}`;
const FEEDBACK_URL = `${DETAIL_URL}/feedback`;
const KEYS_EVIDENCE = "e0000000-0000-0000-0000-000000000001";
const INCIDENTS_EVIDENCE = "e0000000-0000-0000-0000-000000000002";
// Cited by the diagnosis but not returned as supporting evidence, as the API does for evidence of
// another investigation or customer.
const UNRETURNED_EVIDENCE = "e0000000-0000-0000-0000-000000000099";

const DIAGNOSIS: Diagnosis = {
  confidence: "moderate",
  confidence_label: "Moderate",
  root_cause: {
    statement: "The rotated API key was revoked before clients switched to the new key.",
    evidence_ids: [KEYS_EVIDENCE, UNRETURNED_EVIDENCE],
  },
  verified_facts: [
    {
      statement: "Authentication failed 42 times since the rotation.",
      evidence_ids: [KEYS_EVIDENCE],
    },
  ],
  hypotheses: [{ statement: "Some clients cache the old key.", evidence_ids: [] }],
  limitations: ["Client-side logs were not available."],
  next_steps: ["Confirm which clients still send the old key.", "Reissue a key if needed."],
  escalation: { recommended: true, reason: "Production traffic is affected." },
  supporting_evidence: [
    {
      id: KEYS_EVIDENCE,
      source: "mcp:get_api_authentication_diagnostics",
      outcome: "observed",
      summary: "2 API keys (1 active, 1 revoked); 42 authentication failures since 2026-11-06.",
      observed_at: "2026-11-13T10:40:00Z",
    },
    {
      id: INCIDENTS_EVIDENCE,
      source: "mcp:get_service_incidents",
      outcome: "unavailable",
      summary: "Tool get_service_incidents was unavailable.",
      observed_at: "2026-11-13T10:40:05Z",
    },
  ],
  created_at: "2026-11-13T10:41:00Z",
};

const COMPLETED: InvestigationDetail = {
  id: ID,
  customer_reference: "CUST-1001",
  problem_description: "API authentication failures",
  status: "completed",
  diagnosis: DIAGNOSIS,
  validation_outcome: null,
  customer_access_verified_at: null,
  created_at: "2026-11-13T10:39:00Z",
  updated_at: "2026-11-13T10:42:00Z",
};

const RUNNING: InvestigationDetail = { ...COMPLETED, status: "running", diagnosis: null };

const KEYS_EVIDENCE_SUMMARY = DIAGNOSIS.supporting_evidence[0].summary;

/** Evidence collected during the investigation that the diagnosis does not cite. */
const UNCITED_EVENT = {
  id: "e0000000-0000-0000-0000-000000000003",
  source: "mcp:get_import_diagnostics",
  outcome: "observed",
  summary: "No failed imports in the last 7 days.",
  observed_at: "2026-11-13T10:40:02Z",
};

/** Answers the investigation with `respond`, and its feedback as not yet given. */
function detailResponse(respond: () => Response | Promise<Response>) {
  return (url: string) => {
    if (url === FEEDBACK_URL) {
      return jsonResponse(null);
    }
    return url === DETAIL_URL ? respond() : jsonResponse({}, 404);
  };
}

function detailRequests(fetchMock: ReturnType<typeof mockApi>) {
  return fetchMock.mock.calls.filter(([url]) => url === DETAIL_URL);
}

function renderAt(path = `/investigations/${ID}`) {
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  render(<RouterProvider router={router} />);
  return router;
}

function section(name: string) {
  return within(screen.getByRole("region", { name }));
}

/** The row holding the page title and its status badge. */
function titleRow() {
  return screen.getByRole("heading", { level: 1 }).parentElement!;
}

function openTab(name: string) {
  return userEvent.click(screen.getByRole("tab", { name }));
}

/** The expandable rows of all collected evidence, by accessible name. */
function collectedRows(): string[] {
  const list = screen.getByRole("list", { name: "All collected evidence" });
  return Array.from(list.querySelectorAll("details")).map(
    (row) => row.getAttribute("aria-label") ?? "",
  );
}

describe("investigation detail", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("renders the persisted investigation and its diagnosis", async () => {
    const fetchMock = mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );

    renderAt();

    expect(
      await screen.findByRole("heading", { level: 1, name: "API authentication failures" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("navigation", { name: "Breadcrumb" })).toHaveTextContent("44444444");
    expect(titleRow()).toHaveTextContent("Completed");
    expect(screen.getByText("Customer: CUST-1001").parentElement).toHaveTextContent(
      /^44444444·Customer: CUST-1001·Completed /,
    );

    // The Overview tab is selected by default and holds the quick answer.
    expect(screen.getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tabpanel", { name: "Overview" })).toBeInTheDocument();
    const diagnosis = section("Diagnosis");
    expect(diagnosis.getByText(/The rotated API key was revoked/)).toBeInTheDocument();
    expect(diagnosis.getByText("Moderate")).toBeInTheDocument();
    expect(diagnosis.getByText("Recommended")).toBeInTheDocument();
    expect(diagnosis.getByText(/Escalation recommended/).closest("p")).toHaveTextContent(
      "Production traffic is affected.",
    );
    expect(section("Limitations").getByText("Client-side logs were not available.")).toBeVisible();
    const steps = section("Recommended next steps").getAllByRole("listitem");
    expect(steps.map((step) => step.textContent)).toEqual(
      DIAGNOSIS.next_steps.map((step, index) => `${index + 1}${step}`),
    );
    // Findings and evidence are not repeated on the Overview.
    expect(screen.queryByRole("region", { name: "Findings" })).not.toBeInTheDocument();
    const overviewPanel = within(screen.getByRole("tabpanel", { name: "Overview" }));
    expect(overviewPanel.queryByText(KEYS_EVIDENCE_SUMMARY)).not.toBeInTheDocument();

    await openTab("Findings & Evidence");

    expect(screen.getByRole("tabpanel", { name: "Findings & Evidence" })).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Diagnosis" })).not.toBeInTheDocument();
    expect(
      section("Findings").getByText("Authentication failed 42 times since the rotation."),
    ).toBeInTheDocument();
    expect(section("Hypotheses").getByText("Some clients cache the old key.")).toBeInTheDocument();
    expect(section("Hypotheses").getByText("Cites no evidence.")).toBeInTheDocument();
    expect(detailRequests(fetchMock)).toHaveLength(1);
  });

  it("states that escalation is not required", async () => {
    const diagnosis = { ...DIAGNOSIS, escalation: { recommended: false, reason: null } };
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...COMPLETED, diagnosis })),
    );

    renderAt();

    const card = within(await screen.findByRole("region", { name: "Diagnosis" }));
    expect(card.getByText("Not required")).toBeInTheDocument();
    expect(card.queryByText(/Escalation recommended/)).not.toBeInTheDocument();
  });

  it("switches tabs with the arrow keys", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );
    renderAt();
    const overview = await screen.findByRole("tab", { name: "Overview" });
    const evidence = screen.getByRole("tab", { name: "Findings & Evidence" });
    expect(evidence).toHaveAttribute("tabindex", "-1");

    overview.focus();
    await userEvent.keyboard("{ArrowRight}");

    expect(evidence).toHaveFocus();
    expect(evidence).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("region", { name: "Findings" })).toBeInTheDocument();

    await userEvent.keyboard("{Home}");
    expect(overview).toHaveFocus();
    expect(screen.getByRole("region", { name: "Diagnosis" })).toBeInTheDocument();
  });

  it("shortens a long problem description in the title and keeps the full text", async () => {
    const description = `${"Imports fail after the key rotation. ".repeat(5)}Request req_1234.`;
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...COMPLETED, problem_description: description })),
    );

    renderAt();

    const title = await screen.findByRole("heading", { level: 1 });
    expect(title.textContent).toMatch(/^Imports fail after the key rotation\..*…$/);
    expect(title.textContent!.length).toBeLessThanOrEqual(121);
    expect(screen.getByText("Full problem description")).toBeInTheDocument();
    expect(screen.getByText(description)).toBeInTheDocument();
  });

  it("does not repeat a short problem description", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );

    renderAt();

    await screen.findByRole("heading", { level: 1, name: "API authentication failures" });
    expect(screen.queryByText("Full problem description")).not.toBeInTheDocument();
  });

  it("links citations to the cited evidence with safe summaries and details", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );

    renderAt();

    // The root cause cites the authentication evidence; the reference the API did not return is
    // not linked.
    const citation = await screen.findByRole("link", {
      name: "Evidence 1: API authentication diagnostics",
    });
    // A real link to the evidence's URL fragment, so it also works in a new tab.
    expect(citation).toHaveAttribute("href", `/investigations/${ID}#evidence-${KEYS_EVIDENCE}`);
    expect(document.querySelector(`a[href$="#evidence-${UNRETURNED_EVIDENCE}"]`)).toBeNull();

    // Following the citation opens the cited evidence on the Findings & Evidence tab.
    await userEvent.click(citation);

    expect(screen.getByRole("tab", { name: "Findings & Evidence" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    const keys = document.getElementById(`evidence-${KEYS_EVIDENCE}`) as HTMLDetailsElement;
    expect(keys).toHaveAttribute("aria-label", "Evidence 1: API authentication diagnostics");
    expect(keys.open).toBe(true);
    expect(keys.querySelector("summary")).toHaveFocus();
    expect(keys).toHaveTextContent(KEYS_EVIDENCE_SUMMARY);
    expect(keys).toHaveTextContent("mcp:get_api_authentication_diagnostics");
    expect(keys).toHaveTextContent(KEYS_EVIDENCE);

    const incidents = document.getElementById(`evidence-${INCIDENTS_EVIDENCE}`)!;
    expect(incidents).toHaveAttribute("aria-label", "Evidence 2: Service incidents");
    expect(within(incidents).getByText("Unavailable")).toBeInTheDocument();
    expect((incidents as HTMLDetailsElement).open).toBe(false);
  });

  it("shows each finding's evidence collapsed and all collected evidence", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );
    renderAt();
    await screen.findByRole("region", { name: "Diagnosis" });
    act(() => FakeEventSource.latest().open());
    // Evidence the diagnosis does not cite arrives only from the event stream.
    emit("evidence", KEYS_EVENT);
    emit("evidence", UNCITED_EVENT);
    emit("evidence", INCIDENTS_EVENT);

    await openTab("Findings & Evidence");

    const fact = section("Findings").getByRole("listitem");
    const factRow = within(fact).getByRole("group", {
      name: "Evidence 1: API authentication diagnostics",
    }) as HTMLDetailsElement;
    expect(factRow.open).toBe(false);
    await userEvent.click(within(factRow).getByText("Evidence 1: API authentication diagnostics"));
    expect(factRow.open).toBe(true);
    expect(factRow).toHaveTextContent(KEYS_EVIDENCE_SUMMARY);

    expect(section("All collected evidence").getByRole("heading")).toHaveTextContent(
      "All collected evidence (3)",
    );
    expect(collectedRows()).toEqual([
      "Evidence 1: API authentication diagnostics",
      "Not cited: Import diagnostics",
      "Evidence 2: Service incidents",
    ]);
    const rows = screen
      .getByRole("list", { name: "All collected evidence" })
      .querySelectorAll("details");
    rows.forEach((row) => expect(row.open).toBe(false));
  });

  it("marks a partly unavailable citation without dropping the shown evidence", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );

    renderAt();

    // The root cause cites one returned and one unreturned piece of evidence.
    const rootCause = (await screen.findByText(/The rotated API key was revoked/)).closest(
      "p",
    ) as HTMLElement;
    expect(
      within(rootCause).getByRole("link", { name: "Evidence 1: API authentication diagnostics" }),
    ).toBeInTheDocument();
    expect(within(rootCause).getByText("1 more cited item unavailable")).toBeInTheDocument();
    expect(rootCause).not.toHaveTextContent(UNRETURNED_EVIDENCE);
    // The finding cites only returned evidence, so it is not marked.
    await openTab("Findings & Evidence");
    expect(section("Findings").queryByText(/unavailable/)).not.toBeInTheDocument();
  });

  it("marks findings whose cited evidence is all unavailable and keeps their category", async () => {
    const missing = "e0000000-0000-0000-0000-000000000098";
    const diagnosis: Diagnosis = {
      ...DIAGNOSIS,
      root_cause: { statement: "The key was revoked.", evidence_ids: [UNRETURNED_EVIDENCE] },
      verified_facts: [
        { statement: "Failures started on Monday.", evidence_ids: [UNRETURNED_EVIDENCE, missing] },
      ],
      hypotheses: [{ statement: "Clients cache the old key.", evidence_ids: [missing] }],
      supporting_evidence: [],
    };
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...COMPLETED, diagnosis })),
    );

    renderAt();

    const diagnosisSection = within(await screen.findByRole("region", { name: "Diagnosis" }));
    expect(diagnosisSection.getByText("The key was revoked.").closest("p")).toHaveTextContent(
      "Cited evidence unavailable",
    );
    expect(screen.queryAllByRole("link", { name: /^Evidence \d/ })).toHaveLength(0);

    await openTab("Findings & Evidence");
    const fact = section("Findings").getByRole("listitem");
    expect(fact).toHaveTextContent("Failures started on Monday.");
    expect(fact).toHaveTextContent("2 cited evidence items unavailable");
    const hypothesis = section("Hypotheses").getByRole("listitem");
    expect(hypothesis).toHaveTextContent("Clients cache the old key.");
    expect(hypothesis).toHaveTextContent("Cited evidence unavailable");
    expect(screen.queryAllByRole("group", { name: /^Evidence \d/ })).toHaveLength(0);
  });

  it("renders a citation group of 20 distinct evidence references", async () => {
    const evidence = Array.from({ length: 20 }, (_, index) => ({
      id: `f0000000-0000-0000-0000-${String(index + 1).padStart(12, "0")}`,
      source: "mcp:get_import_diagnostics",
      outcome: "observed" as const,
      summary: `Import ${index + 1} failed.`,
      observed_at: "2026-11-13T10:40:00Z",
    }));
    const ids = evidence.map(({ id }) => id);
    const diagnosis: Diagnosis = {
      ...DIAGNOSIS,
      root_cause: { statement: "Every import failed.", evidence_ids: ids },
      verified_facts: [],
      hypotheses: [],
      supporting_evidence: evidence,
    };
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...COMPLETED, diagnosis })),
    );

    renderAt();

    const rootCause = (await screen.findByText(/Every import failed/)).closest("p") as HTMLElement;
    const citations = within(rootCause).getAllByRole("link");
    expect(citations.map((link) => link.textContent)).toEqual(
      ids.map((_, index) => String(index + 1)),
    );
    expect(citations.map((link) => link.getAttribute("href"))).toEqual(
      ids.map((id) => `/investigations/${ID}#evidence-${id}`),
    );
    // Citations are separate inline boxes divided by spaces, not one unbreakable flex row, so
    // the browser can wrap them across lines.
    citations.forEach((link) => expect(link.parentElement?.textContent).toMatch(/^ \d+$/));
    expect(rootCause.querySelector(".inline-flex, .whitespace-nowrap")).toBeNull();
    expect(within(rootCause).queryByText(/unavailable/)).not.toBeInTheDocument();
  });

  it("states when the evidence does not establish a root cause", async () => {
    const insufficient: Diagnosis = {
      ...DIAGNOSIS,
      confidence: "insufficient_evidence",
      confidence_label: "Insufficient evidence",
      root_cause: null,
      verified_facts: [],
      hypotheses: [],
      next_steps: [],
      escalation: { recommended: false, reason: null },
      supporting_evidence: [],
    };
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...COMPLETED, diagnosis: insufficient })),
    );

    renderAt();

    const diagnosis = within(await screen.findByRole("region", { name: "Diagnosis" }));
    expect(
      diagnosis.getByText("No root cause could be established from the available evidence."),
    ).toBeInTheDocument();
    expect(diagnosis.getByText("Insufficient evidence")).toBeInTheDocument();
    expect(diagnosis.queryByText(/Escalation recommended/)).not.toBeInTheDocument();
    expect(
      section("Recommended next steps").getByText("No next steps were recommended."),
    ).toBeVisible();

    await openTab("Findings & Evidence");
    expect(section("Findings").getByText("No findings were reported.")).toBeVisible();
    expect(section("Hypotheses").getByText("No hypotheses were proposed.")).toBeVisible();

    // Nothing was collected only once the replay of the stored evidence has finished.
    const evidence = section("All collected evidence");
    expect(evidence.getByText("Loading collected evidence…")).toBeVisible();
    expect(evidence.queryByText("No evidence was collected.")).not.toBeInTheDocument();
    act(() => FakeEventSource.latest().open());
    emit("end", { status: "completed", updated_at: COMPLETED.updated_at });
    expect(evidence.getByText("No evidence was collected.")).toBeVisible();
    expect(evidence.queryByText("Loading collected evidence…")).not.toBeInTheDocument();
  });

  it("explains a failed investigation", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...COMPLETED, status: "failed", diagnosis: null })),
    );

    renderAt();

    const failed = within(await screen.findByRole("region", { name: "Investigation failed" }));
    expect(failed.getByText(/stopped before producing a diagnosis/)).toBeInTheDocument();
    expect(failed.getByRole("link", { name: "New investigation" })).toHaveAttribute(
      "href",
      "/investigations/new",
    );
    expect(screen.queryByRole("region", { name: "Diagnosis" })).not.toBeInTheDocument();
  });

  it("shows an incomplete investigation without a diagnosis", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(RUNNING)),
    );

    renderAt();

    const running = within(
      await screen.findByRole("region", { name: "Investigation in progress" }),
    );
    expect(running.getByText(/appears here when the investigation completes/)).toBeVisible();
    expect(titleRow()).toHaveTextContent("In progress");
    expect(screen.getByText("Customer: CUST-1001").parentElement).toHaveTextContent(/·Created /);
  });

  it("shows evidence collected so far on the Findings & Evidence tab while running", async () => {
    await renderRunning();
    await openTab("Findings & Evidence");

    expect(
      section("Findings").getByText("Findings appear here when the investigation completes."),
    ).toBeVisible();
    expect(
      section("All collected evidence").getByText(
        "Evidence appears here as the investigation collects it.",
      ),
    ).toBeVisible();

    emit("evidence", KEYS_EVENT);

    // Without a diagnosis, evidence is neither cited nor marked as not cited.
    expect(collectedRows()).toEqual(["API authentication diagnostics"]);
  });

  it("shows a queued investigation", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...RUNNING, status: "pending" })),
    );

    renderAt();

    expect(await screen.findByRole("region", { name: "Investigation queued" })).toBeVisible();
  });

  it("reports an unknown or inaccessible investigation as not found", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ detail: "Not found." }, 404)),
    );

    renderAt();

    expect(
      await screen.findByRole("heading", { name: "Investigation not found" }),
    ).toBeInTheDocument();
  });

  it("reports an invalid investigation ID as not found", async () => {
    mockApi(undefined, (url) =>
      url === "/api/investigations/INV-104"
        ? jsonResponse({ detail: [] }, 422)
        : jsonResponse({}, 404),
    );

    renderAt("/investigations/INV-104");

    expect(
      await screen.findByRole("heading", { name: "Investigation not found" }),
    ).toBeInTheDocument();
  });

  it("shows an error and loads the investigation again on retry", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    let failing = true;
    mockApi(
      undefined,
      detailResponse(() =>
        failing ? jsonResponse({ detail: "Unavailable" }, 503) : jsonResponse(COMPLETED),
      ),
    );

    renderAt();

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("The investigation could not be loaded");
    failing = false;
    await userEvent.click(within(alert).getByRole("button", { name: "Try again" }));

    expect(await screen.findByRole("region", { name: "Diagnosis" })).toBeInTheDocument();
  });

  it("returns to the login page when the session is no longer valid", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ detail: "Not authenticated." }, 401)),
    );

    const router = renderAt();

    expect(await screen.findByRole("link", { name: "Sign in" })).toBeInTheDocument();
    expect(router.state.location.pathname).toBe("/login");
  });
});

const EVENTS_URL = `/api/investigations/${ID}/events`;

const KEYS_EVENT = DIAGNOSIS.supporting_evidence[0];
const INCIDENTS_EVENT = DIAGNOSIS.supporting_evidence[1];

/** Any visible message about the event stream's connection. */
const CONNECTION_MESSAGE = /live updates|reconnecting/i;

function activityPanel() {
  return within(screen.getByRole("complementary", { name: "Activity" }));
}

/** The `datetime` of the timeline's Started entry, or `null` if it shows no time. */
function startedTime(): string | null {
  const started = activityPanel().getByText("Started").closest("li")!;
  return started.querySelector("time")?.getAttribute("datetime") ?? null;
}

function timelineTitles(): string[] {
  const timeline = activityPanel().getByRole("list", { name: "Activity timeline" });
  return within(timeline)
    .getAllByRole("listitem")
    .map((item) => item.querySelector("p")?.textContent ?? "");
}

function emit(type: string, data: unknown, source = FakeEventSource.latest()) {
  act(() => source.emit(type, data));
}

/** Waits for the page to open an event stream; it opens in an effect after rendering. */
function openedStream(): Promise<FakeEventSource> {
  return vi.waitFor(() => FakeEventSource.latest());
}

/** Renders a running investigation and waits until its event stream is open. */
async function renderRunning() {
  let investigation: InvestigationDetail = RUNNING;
  const fetchMock = mockApi(
    undefined,
    detailResponse(() => jsonResponse(investigation)),
  );
  const router = renderAt();
  await screen.findByRole("region", { name: "Investigation in progress" });
  const source = await openedStream();
  act(() => source.open());
  return {
    fetchMock,
    router,
    source,
    setInvestigation: (value: InvestigationDetail) => {
      investigation = value;
    },
  };
}

describe("investigation live progress", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("follows the event stream and adds new activity at the bottom", async () => {
    const pending = { ...RUNNING, status: "pending" as const };
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(pending)),
    );
    renderAt();
    await screen.findByRole("region", { name: "Investigation queued" });
    const source = await openedStream();
    expect(source.url).toBe(EVENTS_URL);
    expect(activityPanel().getByText("Connecting to live updates…")).toBeInTheDocument();

    act(() => source.open());
    emit("status", { status: "pending", updated_at: "2026-11-13T10:39:00Z" });
    // A live stream needs no connection message; the last entry shows the progress.
    expect(activityPanel().queryByText(CONNECTION_MESSAGE)).not.toBeInTheDocument();
    expect(timelineTitles()).toEqual(["Queued", "Waiting to start…"]);

    emit("status", { status: "running", updated_at: "2026-11-13T10:39:30Z" });
    emit("evidence", KEYS_EVENT);
    emit("evidence", INCIDENTS_EVENT);

    expect(timelineTitles()).toEqual([
      "Queued",
      "Started",
      "Evidence collected: API authentication diagnostics",
      "Unavailable: Service incidents",
      "Investigating…",
    ]);
    expect(activityPanel().getByText(KEYS_EVENT.summary)).toBeInTheDocument();
    // The active investigation's spinner uses the accent color; ordinary markers stay neutral.
    const markers = within(activityPanel().getByRole("list", { name: "Activity timeline" }))
      .getAllByRole("listitem")
      .map((item) => item.querySelector("svg")!.getAttribute("class"));
    expect(markers.at(-1)).toMatch(/animate-spin.*text-accent/);
    markers.slice(0, -1).forEach((marker) => expect(marker).toMatch(/text-muted/));
    expect(titleRow()).toHaveTextContent("In progress");
  });

  it("does not repeat replayed evidence after reconnecting", async () => {
    const { source } = await renderRunning();
    emit("evidence", KEYS_EVENT);

    act(() => source.disconnect());
    expect(activityPanel().getByText("Connection lost. Reconnecting…")).toBeInTheDocument();
    // Without a live stream the page cannot tell whether the investigation is progressing.
    expect(timelineTitles()).not.toContain("Investigating…");

    act(() => source.open());
    emit("evidence", KEYS_EVENT);
    emit("evidence", INCIDENTS_EVENT);

    expect(activityPanel().queryByText(CONNECTION_MESSAGE)).not.toBeInTheDocument();
    expect(timelineTitles()).toEqual([
      "Queued",
      "Started",
      "Evidence collected: API authentication diagnostics",
      "Unavailable: Service incidents",
      "Investigating…",
    ]);
  });

  it("shows the customer verification once across reconnects before and after evidence", async () => {
    const { source } = await renderRunning();
    const running = {
      status: "running",
      updated_at: "2026-11-13T10:39:30Z",
      customer_access_verified_at: "2026-11-13T10:39:30Z",
    };
    emit("status", running);
    const verified = ["Queued", "Started", "Customer access verified"];
    expect(timelineTitles()).toEqual([...verified, "Investigating…"]);

    act(() => source.disconnect());
    act(() => source.open());
    emit("status", running);
    expect(timelineTitles()).toEqual([...verified, "Investigating…"]);

    emit("evidence", KEYS_EVENT);
    act(() => source.disconnect());
    act(() => source.open());
    emit("status", running);
    expect(timelineTitles()).toEqual([
      ...verified,
      "Evidence collected: API authentication diagnostics",
      "Investigating…",
    ]);
  });

  it("shows a reloaded running investigation as started and verified before its stream responds", async () => {
    const startedAt = "2026-11-13T10:39:30Z";
    mockApi(
      undefined,
      detailResponse(() =>
        jsonResponse({
          ...RUNNING,
          updated_at: startedAt,
          customer_access_verified_at: "2026-11-13T10:39:45Z",
        }),
      ),
    );
    renderAt();
    await openedStream();

    expect(timelineTitles()).toEqual(["Queued", "Started", "Customer access verified"]);
    expect(startedTime()).toBe(startedAt);
  });

  it.each([
    { status: "completed" as const, end: "Completed" },
    { status: "failed" as const, end: "Failed" },
  ])(
    "shows a $status investigation as started, without a time, when only its end is replayed",
    async ({ status, end }) => {
      const finished = {
        ...COMPLETED,
        status,
        diagnosis: status === "completed" ? DIAGNOSIS : null,
        customer_access_verified_at: "2026-11-13T10:39:30Z",
      };
      mockApi(
        undefined,
        detailResponse(() => jsonResponse(finished)),
      );
      renderAt();
      const source = await openedStream();
      const expected = ["Queued", "Started", "Customer access verified"];
      expect(timelineTitles()).toEqual([...expected, end]);

      act(() => source.open());
      emit("evidence", KEYS_EVENT);
      emit("status", finished);
      emit("end", finished);

      expect(timelineTitles()).toEqual([
        ...expected,
        "Evidence collected: API authentication diagnostics",
        end,
      ]);
      // The start time is not stored, and no other time stands in for it.
      expect(startedTime()).toBeNull();
    },
  );

  it("shows a pending investigation as started when its reconnected stream reports only its end", async () => {
    let investigation: InvestigationDetail = { ...RUNNING, status: "pending" };
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(investigation)),
    );
    renderAt();
    const source = await openedStream();
    act(() => source.open());
    emit("status", { status: "pending", updated_at: RUNNING.created_at });
    expect(timelineTitles()).not.toContain("Started");

    act(() => source.disconnect());
    act(() => source.open());
    emit("status", {
      status: "completed",
      updated_at: COMPLETED.updated_at,
      customer_access_verified_at: "2026-11-13T10:39:30Z",
    });

    // The final status entry waits for the finished investigation to be loaded.
    expect(timelineTitles()).toEqual(["Queued", "Started", "Customer access verified"]);
    expect(startedTime()).toBeNull();
    investigation = { ...COMPLETED, customer_access_verified_at: "2026-11-13T10:39:30Z" };
    emit("end", { status: "completed", updated_at: COMPLETED.updated_at });
    await vi.waitFor(() =>
      expect(timelineTitles()).toEqual([
        "Queued",
        "Started",
        "Customer access verified",
        "Completed",
      ]),
    );
    expect(startedTime()).toBeNull();
  });

  it("shows a verification reported while the status and update time stay the same", async () => {
    await renderRunning();
    const running = { status: "running", updated_at: "2026-11-13T10:39:30Z" };
    emit("status", { ...running, customer_access_verified_at: null });
    emit("evidence", KEYS_EVENT);
    expect(timelineTitles()).not.toContain("Customer access verified");

    emit("status", { ...running, customer_access_verified_at: "2026-11-13T10:40:30Z" });

    expect(timelineTitles()).toEqual([
      "Queued",
      "Started",
      "Customer access verified",
      "Evidence collected: API authentication diagnostics",
      "Investigating…",
    ]);
    expect(startedTime()).toBe(running.updated_at);
  });

  it("shows replayed evidence before the status of a reloaded investigation", async () => {
    await renderRunning();
    // A new stream replays the stored evidence, then reports the current status.
    emit("evidence", KEYS_EVENT);
    emit("status", { status: "running", updated_at: "2026-11-13T10:39:30Z" });

    expect(timelineTitles()).toEqual([
      "Queued",
      "Started",
      "Evidence collected: API authentication diagnostics",
      "Investigating…",
    ]);
  });

  it("loads the diagnosis when the investigation ends", async () => {
    const { fetchMock, source, setInvestigation } = await renderRunning();
    emit("evidence", KEYS_EVENT);
    setInvestigation(COMPLETED);

    emit("status", { status: "completed", updated_at: COMPLETED.updated_at });
    emit("end", { status: "completed", updated_at: COMPLETED.updated_at });

    expect(await screen.findByRole("region", { name: "Diagnosis" })).toBeInTheDocument();
    expect(source.readyState).toBe(FakeEventSource.CLOSED);
    expect(detailRequests(fetchMock)).toHaveLength(2);
    expect(FakeEventSource.instances).toHaveLength(1);
    expect(timelineTitles().at(-1)).toBe("Completed");
    expect(activityPanel().queryByText(CONNECTION_MESSAGE)).not.toBeInTheDocument();
  });

  it("shows diagnosis activity live and the review outcome once the investigation ends", async () => {
    const { source, setInvestigation } = await renderRunning();
    const preparing = {
      id: "a0000000-0000-0000-0000-000000000001",
      kind: "diagnosis_started",
      created_at: "2026-11-13T10:40:00Z",
    };
    const reviewing = {
      ...preparing,
      id: "a0000000-0000-0000-0000-000000000002",
      kind: "review_started",
    };
    emit("evidence", KEYS_EVENT);
    emit("activity", preparing);
    emit("activity", reviewing);
    // A reconnecting stream replays all activity; it is shown once.
    act(() => source.disconnect());
    act(() => source.open());
    emit("activity", preparing);
    emit("activity", reviewing);
    expect(timelineTitles()).toEqual([
      "Queued",
      "Started",
      "Evidence collected: API authentication diagnostics",
      "Preparing diagnosis",
      "Reviewing diagnosis",
      "Investigating…",
    ]);

    setInvestigation({ ...COMPLETED, validation_outcome: "unavailable" });
    emit("status", { status: "completed", updated_at: COMPLETED.updated_at });
    emit("end", { status: "completed", updated_at: COMPLETED.updated_at });

    await screen.findByRole("region", { name: "Diagnosis" });
    await vi.waitFor(() => expect(timelineTitles()).toContain("Review unavailable"));
    expect(timelineTitles().slice(-4)).toEqual([
      "Preparing diagnosis",
      "Reviewing diagnosis",
      "Review unavailable",
      "Completed",
    ]);
    // The narrow-screen disclosure shows the same timeline.
    const disclosure = screen.getByText("Activity", { selector: "summary" }).closest("details")!;
    expect(within(disclosure).getByText("Review unavailable")).toBeInTheDocument();
    // The amber disclosure with the diagnosis is unchanged.
    expect(screen.getByRole("region", { name: "Review unavailable" })).toBeVisible();
  });

  it("keeps the final status out of the timeline until the review outcome is loaded", async () => {
    let respond: (response: Response) => void = () => {};
    let held = false;
    mockApi(
      undefined,
      detailResponse(() =>
        held ? new Promise<Response>((resolve) => (respond = resolve)) : jsonResponse(RUNNING),
      ),
    );
    renderAt();
    await screen.findByRole("region", { name: "Investigation in progress" });
    const source = await openedStream();
    act(() => source.open());
    emit("status", { status: "running", updated_at: RUNNING.updated_at });
    emit("evidence", KEYS_EVENT);
    emit("activity", {
      id: "a0000000-0000-0000-0000-000000000001",
      kind: "diagnosis_started",
      created_at: "2026-11-13T10:40:00Z",
    });
    held = true;

    emit("status", { status: "failed", updated_at: COMPLETED.updated_at });
    emit("end", { status: "failed", updated_at: COMPLETED.updated_at });

    // The page status follows the stream at once; the timeline waits for the outcome.
    expect(titleRow()).toHaveTextContent("Failed");
    const waiting = timelineTitles();
    expect(waiting.at(-1)).toBe("Preparing diagnosis");
    expect(waiting).not.toContain("Failed");
    expect(waiting).not.toContain("Investigating…");

    await act(async () =>
      respond(
        jsonResponse({
          ...COMPLETED,
          status: "failed",
          diagnosis: null,
          validation_outcome: "unsuccessful",
        }),
      ),
    );

    await vi.waitFor(() =>
      expect(timelineTitles().slice(-3)).toEqual([
        "Preparing diagnosis",
        "Review unsuccessful",
        "Failed",
      ]),
    );
  });

  it("shows the existing error view when the final details cannot be loaded, then the outcome on retry", async () => {
    let failing = false;
    let investigation: InvestigationDetail = RUNNING;
    vi.spyOn(console, "error").mockImplementation(() => {});
    mockApi(
      undefined,
      detailResponse(() =>
        failing ? jsonResponse({ detail: "Unavailable" }, 500) : jsonResponse(investigation),
      ),
    );
    renderAt();
    await screen.findByRole("region", { name: "Investigation in progress" });
    const source = await openedStream();
    act(() => source.open());
    emit("status", { status: "running", updated_at: RUNNING.updated_at });
    failing = true;

    emit("status", { status: "completed", updated_at: COMPLETED.updated_at });
    emit("end", { status: "completed", updated_at: COMPLETED.updated_at });

    expect(await screen.findByText("The investigation could not be loaded")).toBeInTheDocument();
    failing = false;
    investigation = { ...COMPLETED, validation_outcome: "accepted" };
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));

    await screen.findByRole("region", { name: "Diagnosis" });
    await vi.waitFor(() =>
      expect(timelineTitles().slice(-2)).toEqual(["Diagnosis passed review", "Completed"]),
    );
  });

  it("replays a completed investigation without loading it again", async () => {
    const fetchMock = mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );
    renderAt();
    await screen.findByRole("region", { name: "Diagnosis" });
    const source = await openedStream();
    act(() => source.open());

    emit("evidence", KEYS_EVENT);
    emit("evidence", INCIDENTS_EVENT);
    emit("status", { status: "completed", updated_at: COMPLETED.updated_at });
    emit("end", { status: "completed", updated_at: COMPLETED.updated_at });

    expect(timelineTitles()).toEqual([
      "Queued",
      "Started",
      "Evidence collected: API authentication diagnostics",
      "Unavailable: Service incidents",
      "Completed",
    ]);
    expect(detailRequests(fetchMock)).toHaveLength(1);
  });

  it("lists persisted evidence, including uncited evidence, when a completed investigation is opened or reloaded", async () => {
    const fetchMock = mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );

    /** Opens the page and replays the stored evidence as the API does for a finished investigation. */
    async function openAndReplay() {
      renderAt();
      await screen.findByRole("region", { name: "Diagnosis" });
      const source = await openedStream();
      act(() => source.open());
      emit("evidence", KEYS_EVENT, source);
      emit("evidence", UNCITED_EVENT, source);
      emit("evidence", INCIDENTS_EVENT, source);
      emit("status", { status: "completed", updated_at: COMPLETED.updated_at }, source);
      emit("end", { status: "completed", updated_at: COMPLETED.updated_at }, source);
      expect(source.readyState).toBe(FakeEventSource.CLOSED);
      await openTab("Findings & Evidence");
    }

    function expectAllCollectedEvidence() {
      expect(section("All collected evidence").getByRole("heading")).toHaveTextContent(
        "All collected evidence (3)",
      );
      expect(collectedRows()).toEqual([
        "Evidence 1: API authentication diagnostics",
        "Not cited: Import diagnostics",
        "Evidence 2: Service incidents",
      ]);
      // The uncited evidence keeps its safe summary and details.
      const uncited = document.getElementById(`evidence-${UNCITED_EVENT.id}`)!;
      expect(uncited).toHaveTextContent(UNCITED_EVENT.summary);
      expect(uncited).toHaveTextContent("mcp:get_import_diagnostics");
    }

    await openAndReplay();
    expectAllCollectedEvidence();
    // The stream's end leaves the collected evidence in place and does not load the page again.
    expect(detailRequests(fetchMock)).toHaveLength(1);

    // A reload starts from scratch: a new page, a new stream, and a full replay.
    cleanup();
    await openAndReplay();
    expectAllCollectedEvidence();
    expect(FakeEventSource.instances).toHaveLength(2);
    expect(detailRequests(fetchMock)).toHaveLength(2);
  });

  it("adds replayed evidence to the Findings & Evidence tab when it is already open", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );
    renderAt();
    await screen.findByRole("region", { name: "Diagnosis" });
    await openTab("Findings & Evidence");

    // Before the replay, only the evidence the diagnosis cites is known.
    expect(collectedRows()).toEqual([
      "Evidence 1: API authentication diagnostics",
      "Evidence 2: Service incidents",
    ]);

    const source = await openedStream();
    act(() => source.open());
    emit("evidence", KEYS_EVENT);
    emit("evidence", UNCITED_EVENT);
    emit("evidence", INCIDENTS_EVENT);
    emit("end", { status: "completed", updated_at: COMPLETED.updated_at });

    // Replayed evidence takes its storage order and cited evidence is not listed twice.
    expect(collectedRows()).toEqual([
      "Evidence 1: API authentication diagnostics",
      "Not cited: Import diagnostics",
      "Evidence 2: Service incidents",
    ]);
  });

  it("marks the evidence as incomplete when the replay is interrupted before uncited evidence arrives", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const fetchMock = mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );
    renderAt();
    await screen.findByRole("region", { name: "Diagnosis" });
    await openTab("Findings & Evidence");
    const source = await openedStream();
    act(() => source.open());
    emit("evidence", KEYS_EVENT);

    act(() => source.disconnect());

    const evidence = section("All collected evidence");
    expect(
      evidence.getByText("Connection lost. Reconnecting… This list may be incomplete."),
    ).toBeVisible();
    expect(evidence.queryByRole("button", { name: "Reconnect" })).not.toBeInTheDocument();

    act(() => source.fail());

    expect(evidence.getByText("Live updates stopped. This list may be incomplete.")).toBeVisible();
    // Only the cited evidence is known; the uncited evidence was never replayed.
    expect(collectedRows()).toEqual([
      "Evidence 1: API authentication diagnostics",
      "Evidence 2: Service incidents",
    ]);
    await vi.waitFor(() => expect(detailRequests(fetchMock)).toHaveLength(2));

    await userEvent.click(evidence.getByRole("button", { name: "Reconnect" }));
    await vi.waitFor(() => expect(FakeEventSource.instances).toHaveLength(2));
    const reopened = FakeEventSource.latest();
    act(() => reopened.open());
    emit("evidence", KEYS_EVENT, reopened);
    emit("evidence", UNCITED_EVENT, reopened);
    emit("evidence", INCIDENTS_EVENT, reopened);
    emit("end", { status: "completed", updated_at: COMPLETED.updated_at }, reopened);

    expect(evidence.queryByText(/may be incomplete/)).not.toBeInTheDocument();
    expect(evidence.queryByText("Loading collected evidence…")).not.toBeInTheDocument();
    expect(collectedRows()).toEqual([
      "Evidence 1: API authentication diagnostics",
      "Not cited: Import diagnostics",
      "Evidence 2: Service incidents",
    ]);
  });

  it("does not report that nothing was collected when the replay stops before any evidence", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const diagnosis: Diagnosis = { ...DIAGNOSIS, supporting_evidence: [] };
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...COMPLETED, diagnosis })),
    );
    renderAt();
    await screen.findByRole("region", { name: "Diagnosis" });
    await openTab("Findings & Evidence");
    const source = await openedStream();

    act(() => source.fail());

    const evidence = section("All collected evidence");
    expect(evidence.getByText("Live updates stopped. This list may be incomplete.")).toBeVisible();
    expect(evidence.getByRole("button", { name: "Reconnect" })).toBeVisible();
    expect(evidence.queryByText("No evidence was collected.")).not.toBeInTheDocument();
  });

  it("shows a failed investigation when the stream ends with failure", async () => {
    const { setInvestigation } = await renderRunning();
    setInvestigation({ ...RUNNING, status: "failed" });

    emit("end", { status: "failed", updated_at: "2026-11-13T10:41:00Z" });

    expect(await screen.findByRole("region", { name: "Investigation failed" })).toBeVisible();
    expect(timelineTitles().at(-1)).toBe("Failed");
  });

  it("shows only safe evidence fields and ignores malformed events", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    await renderRunning();

    emit("evidence", "{not json");
    emit("evidence", {
      ...KEYS_EVENT,
      result: "raw tool result",
      reasoning: "internal model reasoning",
    });

    expect(timelineTitles()).toEqual([
      "Queued",
      "Started",
      "Evidence collected: API authentication diagnostics",
      "Investigating…",
    ]);
    expect(screen.queryByText(/raw tool result/)).not.toBeInTheDocument();
    expect(screen.queryByText(/internal model reasoning/)).not.toBeInTheDocument();
  });

  it("ignores events with missing or invalid fields", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    await renderRunning();

    emit("evidence", { ...INCIDENTS_EVENT, summary: undefined });
    emit("evidence", { ...INCIDENTS_EVENT, id: "" });
    emit("evidence", { ...INCIDENTS_EVENT, outcome: "maybe" });
    emit("evidence", { ...INCIDENTS_EVENT, observed_at: "not a time" });
    emit("evidence", [INCIDENTS_EVENT]);
    emit("evidence", null);
    emit("status", { status: "archived", updated_at: "2026-11-13T10:41:00Z" });
    emit("status", { status: "completed", updated_at: "yesterday" });
    emit("status", { status: "completed" });

    expect(timelineTitles()).toEqual(["Queued", "Started", "Investigating…"]);
    expect(screen.getByRole("region", { name: "Investigation in progress" })).toBeVisible();
    expect(titleRow()).toHaveTextContent("In progress");
    expect(console.error).toHaveBeenCalledTimes(9);
  });

  it("still loads the diagnosis when the end event is malformed", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const { source, setInvestigation } = await renderRunning();
    setInvestigation(COMPLETED);

    emit("end", { status: "completed", updated_at: "not a time" });

    expect(await screen.findByRole("region", { name: "Diagnosis" })).toBeInTheDocument();
    expect(source.readyState).toBe(FakeEventSource.CLOSED);
  });

  it("updates the result from queued to running to completed without a refresh", async () => {
    let respond: () => Promise<Response> = async () =>
      jsonResponse({ ...RUNNING, status: "pending" });
    const fetchMock = mockApi(
      undefined,
      detailResponse(() => respond()),
    );
    renderAt();
    await screen.findByRole("region", { name: "Investigation queued" });
    const source = await openedStream();
    act(() => source.open());

    emit("status", { status: "running", updated_at: "2026-11-13T10:39:30Z" });
    expect(screen.getByRole("region", { name: "Investigation in progress" })).toBeVisible();
    expect(screen.queryByRole("region", { name: "Investigation queued" })).not.toBeInTheDocument();

    let finishLoading = () => {};
    respond = () =>
      new Promise((resolve) => {
        finishLoading = () => resolve(jsonResponse(COMPLETED));
      });
    emit("status", { status: "completed", updated_at: COMPLETED.updated_at });
    emit("end", { status: "completed", updated_at: COMPLETED.updated_at });

    // The stream reports completion first; the diagnosis comes from the API.
    const completed = within(screen.getByRole("region", { name: "Investigation completed" }));
    expect(completed.getByText("Loading the diagnosis…")).toBeVisible();
    expect(
      screen.queryByRole("region", { name: "Investigation in progress" }),
    ).not.toBeInTheDocument();

    await act(async () => finishLoading());

    expect(await screen.findByRole("region", { name: "Diagnosis" })).toBeInTheDocument();
    expect(detailRequests(fetchMock)).toHaveLength(2);
  });

  it("shows a failure reported by the stream before the investigation loads again", async () => {
    await renderRunning();

    emit("status", { status: "failed", updated_at: "2026-11-13T10:41:00Z" });

    expect(screen.getByRole("region", { name: "Investigation failed" })).toBeVisible();
  });

  it("returns to the login page when the stream is refused after the session ended", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const { router } = await renderRunning();
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ detail: "Not authenticated." }, 401)),
    );

    act(() => FakeEventSource.latest().fail());

    expect(await screen.findByRole("link", { name: "Sign in" })).toBeInTheDocument();
    expect(router.state.location.pathname).toBe("/login");
  });

  it("shows not found when the stream is refused after access ended", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    await renderRunning();
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ detail: "Investigation not found." }, 404)),
    );

    act(() => FakeEventSource.latest().fail());

    expect(
      await screen.findByRole("heading", { name: "Investigation not found" }),
    ).toBeInTheDocument();
    expect(FakeEventSource.latest().readyState).toBe(FakeEventSource.CLOSED);
    expect(FakeEventSource.instances).toHaveLength(1);
  });

  it("offers to reconnect when the stream stops but the investigation is accessible", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const { fetchMock, source } = await renderRunning();
    emit("evidence", KEYS_EVENT);

    act(() => source.fail());

    expect(activityPanel().getByText("Live updates stopped.")).toBeInTheDocument();
    expect(timelineTitles()).not.toContain("Investigating…");
    await vi.waitFor(() => expect(detailRequests(fetchMock)).toHaveLength(2));
    await userEvent.click(activityPanel().getByRole("button", { name: "Reconnect" }));

    await vi.waitFor(() => expect(FakeEventSource.instances).toHaveLength(2));
    const reopened = FakeEventSource.latest();
    act(() => reopened.open());
    emit("evidence", KEYS_EVENT, reopened);
    emit("evidence", INCIDENTS_EVENT, reopened);

    expect(timelineTitles()).toEqual([
      "Queued",
      "Started",
      "Evidence collected: API authentication diagnostics",
      "Unavailable: Service incidents",
      "Investigating…",
    ]);
  });
});

describe("investigation progress announcements", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  function announcer() {
    return screen.getByRole("status", { name: "Investigation updates" });
  }

  const LIVE_REGION_SELECTOR = [
    '[aria-live]:not([aria-live="off"])',
    '[role="status"]',
    '[role="alert"]',
    '[role="log"]',
    '[role="marquee"]',
    '[role="timer"]',
  ].join(", ");

  /** Every live region of the investigation page; the shell outside `main` has its own. */
  function investigationLiveRegions(): Element[] {
    return Array.from(screen.getByRole("main").querySelectorAll(LIVE_REGION_SELECTOR));
  }

  it("has one persistent live region and does not make the timeline live", async () => {
    await renderRunning();

    expect(investigationLiveRegions()).toEqual([announcer()]);
    expect(announcer()).toHaveAttribute("aria-live", "polite");
    expect(announcer()).toHaveClass("sr-only");
    // The state found when the page loads is shown, not announced.
    expect(announcer()).toBeEmptyDOMElement();
    const timeline = activityPanel().getByRole("list", { name: "Activity timeline" });
    expect(timeline.closest("[aria-live]")).toBeNull();
  });

  it("announces start and completion in the same mounted region", async () => {
    let respond: () => Promise<Response> = async () =>
      jsonResponse({ ...RUNNING, status: "pending" });
    mockApi(
      undefined,
      detailResponse(() => respond()),
    );
    renderAt();
    await screen.findByRole("region", { name: "Investigation queued" });
    const source = await openedStream();
    const region = announcer();
    expect(investigationLiveRegions()).toEqual([region]);

    act(() => source.open());
    emit("status", { status: "pending", updated_at: RUNNING.created_at });
    expect(region).toBeEmptyDOMElement();

    emit("status", { status: "running", updated_at: "2026-11-13T10:39:30Z" });
    expect(region).toHaveTextContent("Investigation started.");

    emit("evidence", KEYS_EVENT);
    emit("evidence", INCIDENTS_EVENT);
    expect(region).toHaveTextContent(/^Investigation started\.$/);
    expect(investigationLiveRegions()).toEqual([region]);

    // Holds the diagnosis retrieval pending to check the page while it loads.
    let finishLoading = () => {};
    respond = () =>
      new Promise((resolve) => {
        finishLoading = () => resolve(jsonResponse(COMPLETED));
      });
    emit("status", { status: "completed", updated_at: COMPLETED.updated_at });
    emit("end", { status: "completed", updated_at: COMPLETED.updated_at });

    expect(screen.getByText("Loading the diagnosis…")).toBeVisible();
    expect(region).toHaveTextContent(/^Investigation completed\.$/);
    expect(investigationLiveRegions()).toEqual([region]);

    await act(async () => finishLoading());
    await screen.findByRole("region", { name: "Diagnosis" });

    expect(announcer()).toBe(region);
    expect(region).toHaveTextContent(/^Investigation completed\.$/);
    expect(investigationLiveRegions()).toEqual([region]);
  });

  it("announces failure", async () => {
    await renderRunning();

    emit("status", { status: "failed", updated_at: "2026-11-13T10:41:00Z" });

    expect(announcer()).toHaveTextContent("Investigation failed.");
  });

  it("announces a lost and recovered connection once, not the replayed evidence", async () => {
    const { source } = await renderRunning();
    const region = announcer();
    emit("status", { status: "running", updated_at: "2026-11-13T10:39:30Z" });
    emit("evidence", KEYS_EVENT);
    expect(region).toBeEmptyDOMElement();

    act(() => source.disconnect());
    expect(region).toHaveTextContent(/^Connection lost\. Reconnecting\.$/);

    act(() => source.open());
    emit("evidence", KEYS_EVENT);
    emit("evidence", INCIDENTS_EVENT);
    emit("status", { status: "running", updated_at: "2026-11-13T10:39:30Z" });

    expect(region).toHaveTextContent(/^Live updates reconnected\.$/);
  });

  it("announces a stopped stream and its recovery after reconnecting", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const { fetchMock, source } = await renderRunning();

    act(() => source.fail());
    expect(announcer()).toHaveTextContent("Live updates stopped.");
    await vi.waitFor(() => expect(detailRequests(fetchMock)).toHaveLength(2));

    await userEvent.click(activityPanel().getByRole("button", { name: "Reconnect" }));
    await vi.waitFor(() => expect(FakeEventSource.instances).toHaveLength(2));
    act(() => FakeEventSource.latest().open());

    expect(announcer()).toHaveTextContent(/^Live updates reconnected\.$/);
  });

  it("does not announce a finished investigation's replay", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );
    renderAt();
    await screen.findByRole("region", { name: "Diagnosis" });
    const source = await openedStream();

    act(() => source.open());
    emit("evidence", KEYS_EVENT);
    emit("status", { status: "completed", updated_at: COMPLETED.updated_at });
    emit("end", { status: "completed", updated_at: COMPLETED.updated_at });

    expect(announcer()).toBeEmptyDOMElement();
  });
});

describe("investigation tabs and evidence links", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("lets the keyboard enter a tab panel without interactive content", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(RUNNING)),
    );
    renderAt();
    await screen.findByRole("region", { name: "Investigation in progress" });
    const overview = screen.getByRole("tab", { name: "Overview" });
    const evidence = screen.getByRole("tab", { name: "Findings & Evidence" });

    overview.focus();
    await userEvent.tab();
    expect(screen.getByRole("tabpanel", { name: "Overview" })).toHaveFocus();

    await userEvent.tab({ shift: true });
    expect(overview).toHaveFocus();
    await userEvent.keyboard("{ArrowRight}");
    expect(evidence).toHaveFocus();
    await userEvent.tab();
    expect(screen.getByRole("tabpanel", { name: "Findings & Evidence" })).toHaveFocus();
  });

  it("keeps both tab panels linked to their tabs and hides the inactive one", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );
    renderAt();
    await screen.findByRole("region", { name: "Diagnosis" });

    for (const name of ["Findings & Evidence", "Overview"]) {
      const tabs = screen.getAllByRole("tab");
      expect(tabs).toHaveLength(2);
      for (const tab of tabs) {
        const panel = document.getElementById(tab.getAttribute("aria-controls") ?? "");
        expect(panel).toHaveAttribute("role", "tabpanel");
        expect(panel).toHaveAttribute("aria-labelledby", tab.id);
        const selected = tab.getAttribute("aria-selected") === "true";
        if (selected) {
          expect(panel).not.toHaveAttribute("hidden");
          expect(panel).toBeVisible();
        } else {
          expect(panel).toHaveAttribute("hidden");
          expect(panel).not.toBeVisible();
        }
      }
      await openTab(name);
    }
  });

  it("keeps the keyboard out of the hidden tab panel", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );
    renderAt();
    await screen.findByRole("region", { name: "Diagnosis" });
    const evidenceTab = screen.getByRole("tab", { name: "Findings & Evidence" });
    const hiddenPanel = document.getElementById(evidenceTab.getAttribute("aria-controls")!)!;
    // The hidden panel holds focusable evidence rows.
    expect(hiddenPanel.querySelectorAll("summary").length).toBeGreaterThan(0);

    const overviewTab = screen.getByRole("tab", { name: "Overview" });
    overviewTab.focus();
    // The rating buttons share the tab row, after the tabs.
    for (const name of ["Correct", "Partially correct", "Incorrect"]) {
      await userEvent.tab();
      expect(screen.getByRole("button", { name })).toHaveFocus();
    }
    await userEvent.tab();
    expect(screen.getByRole("tabpanel", { name: "Overview" })).toHaveFocus();
    // Tabs through the rest of the page; focus never enters the hidden panel.
    const visited: Element[] = [];
    for (let step = 0; step < 15; step += 1) {
      await userEvent.tab();
      visited.push(document.activeElement!);
    }
    expect(visited.some((element) => hiddenPanel.contains(element))).toBe(false);
    expect(visited).toContain(
      screen.getByRole("link", { name: "Evidence 1: API authentication diagnostics" }),
    );
  });

  it("opens cited evidence from a URL with its fragment", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );

    renderAt(`/investigations/${ID}#evidence-${KEYS_EVIDENCE}`);

    const tab = await screen.findByRole("tab", { name: "Findings & Evidence" });
    expect(tab).toHaveAttribute("aria-selected", "true");
    const row = document.getElementById(`evidence-${KEYS_EVIDENCE}`) as HTMLDetailsElement;
    // The row is opened and focused by an effect that can run after the tab is shown.
    await waitFor(() => expect(row.open).toBe(true));
    expect(row.querySelector("summary")).toHaveFocus();
  });

  it("opens uncited evidence from a URL once the replay delivers it", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );
    renderAt(`/investigations/${ID}#evidence-${UNCITED_EVENT.id}`);
    await screen.findByRole("tabpanel", { name: "Findings & Evidence" });
    expect(document.getElementById(`evidence-${UNCITED_EVENT.id}`)).toBeNull();

    const source = await openedStream();
    act(() => source.open());
    emit("evidence", KEYS_EVENT);
    emit("evidence", UNCITED_EVENT);

    const row = document.getElementById(`evidence-${UNCITED_EVENT.id}`) as HTMLDetailsElement;
    expect(row.open).toBe(true);
    const summary = row.querySelector("summary");
    expect(summary).toHaveFocus();

    // The engineer moves on; later evidence does not take the focus back.
    const elsewhere = screen.getByRole("tab", { name: "Overview" });
    act(() => elsewhere.focus());
    expect(elsewhere).toHaveFocus();
    emit("evidence", INCIDENTS_EVENT);
    emit("status", { status: "completed", updated_at: COMPLETED.updated_at });
    emit("end", { status: "completed", updated_at: COMPLETED.updated_at });
    expect(collectedRows()).toHaveLength(3);
    expect(elsewhere).toHaveFocus();
    expect(summary).not.toHaveFocus();
  });

  it("opens late evidence from a URL without taking the focus the engineer moved before it arrived", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );
    renderAt(`/investigations/${ID}#evidence-${UNCITED_EVENT.id}`);
    await screen.findByRole("tabpanel", { name: "Findings & Evidence" });
    const source = await openedStream();
    act(() => source.open());
    emit("evidence", KEYS_EVENT);
    expect(document.getElementById(`evidence-${UNCITED_EVENT.id}`)).toBeNull();

    // The engineer starts using the page before the linked evidence is replayed.
    const elsewhere = screen.getByRole("tab", { name: "Overview" });
    act(() => elsewhere.focus());

    emit("evidence", UNCITED_EVENT);

    const row = document.getElementById(`evidence-${UNCITED_EVENT.id}`) as HTMLDetailsElement;
    expect(row.open).toBe(true);
    expect(elsewhere).toHaveFocus();
    expect(row.querySelector("summary")).not.toHaveFocus();

    // Later events do not take the focus either.
    emit("evidence", INCIDENTS_EVENT);
    emit("end", { status: "completed", updated_at: COMPLETED.updated_at });
    expect(elsewhere).toHaveFocus();
  });

  it("removes the evidence fragment when another tab is selected", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );
    const router = renderAt(`/investigations/${ID}#evidence-${KEYS_EVIDENCE}`);
    await screen.findByRole("tabpanel", { name: "Findings & Evidence" });

    await openTab("Overview");

    expect(router.state.location.pathname).toBe(`/investigations/${ID}`);
    expect(router.state.location.hash).toBe("");

    // Coming back to the tab does not open the evidence again after the engineer closed it.
    await openTab("Findings & Evidence");
    const row = document.getElementById(`evidence-${KEYS_EVIDENCE}`) as HTMLDetailsElement;
    expect(row.open).toBe(true);
    await userEvent.click(row.querySelector("summary")!);
    expect(row.open).toBe(false);
    await openTab("Overview");
    await openTab("Findings & Evidence");
    expect(row.open).toBe(false);

    // Following the citation again opens it.
    await openTab("Overview");
    await userEvent.click(
      screen.getByRole("link", { name: "Evidence 1: API authentication diagnostics" }),
    );
    expect(router.state.location.hash).toBe(`#evidence-${KEYS_EVIDENCE}`);
    const reopened = document.getElementById(`evidence-${KEYS_EVIDENCE}`) as HTMLDetailsElement;
    expect(reopened.open).toBe(true);
    expect(reopened.querySelector("summary")).toHaveFocus();
  });

  it("restores Overview on Back and the cited evidence on Forward after following a citation", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );
    const router = renderAt();
    const citation = await screen.findByRole("link", {
      name: "Evidence 1: API authentication diagnostics",
    });
    await userEvent.click(citation);
    expect(screen.getByRole("tab", { name: "Findings & Evidence" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    const row = document.getElementById(`evidence-${KEYS_EVIDENCE}`) as HTMLDetailsElement;
    // The engineer closes the evidence before going back.
    await userEvent.click(row.querySelector("summary")!);
    expect(row.open).toBe(false);

    await act(() => router.navigate(-1));

    expect(router.state.location.hash).toBe("");
    expect(screen.getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("region", { name: "Diagnosis" })).toBeVisible();
    expect(screen.queryByRole("tabpanel", { name: "Findings & Evidence" })).not.toBeInTheDocument();

    await act(() => router.navigate(1));

    expect(router.state.location.hash).toBe(`#evidence-${KEYS_EVIDENCE}`);
    expect(screen.getByRole("tab", { name: "Findings & Evidence" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    expect(row.open).toBe(true);
    expect(row.querySelector("summary")).toHaveFocus();

    // Back again still returns to Overview.
    await act(() => router.navigate(-1));
    expect(screen.getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");
  });

  it("restores a tab selected by hand when returning to the page through history", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(COMPLETED)),
    );
    const router = renderAt();
    await screen.findByRole("region", { name: "Diagnosis" });
    await openTab("Findings & Evidence");

    await act(() => router.navigate("/investigations"));
    await screen.findByRole("heading", { level: 1, name: "Investigations" });
    await act(() => router.navigate(-1));

    expect(
      await screen.findByRole("tabpanel", { name: "Findings & Evidence" }),
    ).toBeInTheDocument();
  });
});

describe("investigation accuracy rating", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  const RATING_NAMES = ["Correct", "Partially correct", "Incorrect"];

  function savedFeedback(rating: string) {
    return { rating, created_at: "2026-11-14T09:00:00Z", updated_at: "2026-11-14T09:00:00Z" };
  }

  /**
   * Serves the completed investigation and its feedback: `stored` is returned by `GET`, and each
   * `PUT` is answered by `save`, which by default stores and returns the rating.
   */
  function mockFeedbackApi(
    stored: string | null,
    save?: (rating: string) => Response | Promise<Response>,
  ) {
    let current = stored;
    const respondToSave =
      save ??
      ((rating: string) => {
        current = rating;
        return jsonResponse(savedFeedback(rating));
      });
    return mockApi(undefined, (url, init) => {
      if (url === DETAIL_URL) {
        return jsonResponse(COMPLETED);
      }
      if (url !== FEEDBACK_URL) {
        return jsonResponse({}, 404);
      }
      if (init.method === "PUT") {
        return respondToSave(JSON.parse(init.body as string).rating);
      }
      return jsonResponse(current === null ? null : savedFeedback(current));
    });
  }

  function saves(fetchMock: ReturnType<typeof mockApi>) {
    return fetchMock.mock.calls
      .filter(([url, init]) => url === FEEDBACK_URL && init?.method === "PUT")
      .map(([, init]) => ({
        body: JSON.parse(init!.body as string),
        csrf: (init!.headers as Record<string, string>)["X-CSRF-Token"],
      }));
  }

  function ratingGroup() {
    return within(screen.getByRole("group", { name: "Rate accuracy:" }));
  }

  function pressed(): string[] {
    return ratingGroup()
      .getAllByRole("button")
      .filter((button) => button.getAttribute("aria-pressed") === "true")
      .map((button) => button.getAttribute("aria-label")!);
  }

  async function renderRatable() {
    renderAt();
    await screen.findByRole("region", { name: "Diagnosis" });
    await waitFor(() =>
      expect(screen.getByRole("group", { name: "Rate accuracy:" })).toHaveAttribute(
        "aria-busy",
        "false",
      ),
    );
  }

  it("offers three labeled ratings on both tabs, none selected before rating", async () => {
    mockFeedbackApi(null);

    await renderRatable();

    const buttons = ratingGroup().getAllByRole("button");
    expect(buttons.map((button) => button.getAttribute("aria-label"))).toEqual(RATING_NAMES);
    expect(buttons.map((button) => button.getAttribute("title"))).toEqual(RATING_NAMES);
    expect(pressed()).toEqual([]);
    // The ratings are in the shared tab row, so they stay visible on the other tab.
    expect(screen.getByRole("tablist").parentElement).toContainElement(buttons[0]);
    await openTab("Findings & Evidence");
    expect(ratingGroup().getByRole("button", { name: "Correct" })).toBeVisible();
  });

  it("shows the engineer's saved rating", async () => {
    mockFeedbackApi("partially_correct");

    await renderRatable();

    expect(pressed()).toEqual(["Partially correct"]);
  });

  it("saves a rating with one click and changes it with another", async () => {
    const fetchMock = mockFeedbackApi(null);
    await renderRatable();

    await userEvent.click(ratingGroup().getByRole("button", { name: "Correct" }));

    await waitFor(() => expect(pressed()).toEqual(["Correct"]));
    expect(saves(fetchMock)).toEqual([{ body: { rating: "correct" }, csrf: "csrf-alice" }]);

    await userEvent.click(ratingGroup().getByRole("button", { name: "Incorrect" }));

    await waitFor(() => expect(pressed()).toEqual(["Incorrect"]));
    expect(saves(fetchMock).map((save) => save.body)).toEqual([
      { rating: "correct" },
      { rating: "incorrect" },
    ]);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("does not save the rating that is already selected again", async () => {
    const fetchMock = mockFeedbackApi("correct");
    await renderRatable();

    await userEvent.click(ratingGroup().getByRole("button", { name: "Correct" }));

    expect(saves(fetchMock)).toEqual([]);
    expect(pressed()).toEqual(["Correct"]);
  });

  it("ignores further clicks while a rating is saving", async () => {
    let finishSaving = () => {};
    const fetchMock = mockFeedbackApi(
      null,
      (rating) =>
        new Promise((resolve) => {
          finishSaving = () => resolve(jsonResponse(savedFeedback(rating)));
        }),
    );
    await renderRatable();

    await userEvent.click(ratingGroup().getByRole("button", { name: "Correct" }));
    // The chosen rating is shown while it saves.
    expect(pressed()).toEqual(["Correct"]);
    expect(screen.getByRole("group", { name: "Rate accuracy:" })).toHaveAttribute(
      "aria-busy",
      "true",
    );
    await userEvent.click(ratingGroup().getByRole("button", { name: "Incorrect" }));
    expect(saves(fetchMock)).toHaveLength(1);
    // The clicked button keeps the keyboard focus.
    expect(ratingGroup().getByRole("button", { name: "Incorrect" })).toHaveFocus();

    await act(async () => finishSaving());

    expect(pressed()).toEqual(["Correct"]);
    expect(saves(fetchMock)).toHaveLength(1);
  });

  it("keeps the saved rating when a save fails, and saves on a later try", async () => {
    let fail = true;
    const fetchMock = mockFeedbackApi("correct", (rating) =>
      fail ? jsonResponse({ detail: "Unavailable." }, 503) : jsonResponse(savedFeedback(rating)),
    );
    await renderRatable();

    await userEvent.click(ratingGroup().getByRole("button", { name: "Incorrect" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Your rating could not be saved. Try again.",
    );
    expect(pressed()).toEqual(["Correct"]);

    fail = false;
    await userEvent.click(ratingGroup().getByRole("button", { name: "Incorrect" }));

    await waitFor(() => expect(pressed()).toEqual(["Incorrect"]));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(saves(fetchMock)).toHaveLength(2);
  });

  it("still saves a rating when the saved rating could not be loaded", async () => {
    const fetchMock = mockApi(undefined, (url, init) => {
      if (url === DETAIL_URL) {
        return jsonResponse(COMPLETED);
      }
      if (url === FEEDBACK_URL && init.method === "PUT") {
        return jsonResponse(savedFeedback("correct"));
      }
      return jsonResponse({}, url === FEEDBACK_URL ? 500 : 404);
    });
    renderAt();

    expect(await screen.findByRole("alert")).toHaveTextContent("Your rating could not be loaded.");
    expect(pressed()).toEqual([]);

    await userEvent.click(ratingGroup().getByRole("button", { name: "Correct" }));

    await waitFor(() => expect(pressed()).toEqual(["Correct"]));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(saves(fetchMock)).toHaveLength(1);
  });

  it("shows the stored rating when a failed save was stored anyway", async () => {
    let stored = "correct";
    mockApi(undefined, (url, init) => {
      if (url === DETAIL_URL) {
        return jsonResponse(COMPLETED);
      }
      if (url !== FEEDBACK_URL) {
        return jsonResponse({}, 404);
      }
      if (init.method === "PUT") {
        // The server stores the rating, but its response never arrives.
        stored = JSON.parse(init.body as string).rating;
        return Promise.reject(new TypeError("Network error"));
      }
      return jsonResponse(savedFeedback(stored));
    });
    await renderRatable();

    await userEvent.click(ratingGroup().getByRole("button", { name: "Incorrect" }));

    await waitFor(() =>
      expect(screen.getByRole("group", { name: "Rate accuracy:" })).toHaveAttribute(
        "aria-busy",
        "false",
      ),
    );
    expect(pressed()).toEqual(["Incorrect"]);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("waits for a save still in progress after leaving and returning to the investigation", async () => {
    const OTHER_ID = "55555555-5555-5555-5555-555555555555";
    let stored: string | null = null;
    let inFlight = 0;
    let mostInFlight = 0;
    const commits: (() => void)[] = [];
    const fetchMock = mockApi(undefined, (url, init) => {
      if (url === DETAIL_URL) {
        return jsonResponse(COMPLETED);
      }
      if (url === `/api/investigations/${OTHER_ID}`) {
        return jsonResponse({ ...COMPLETED, id: OTHER_ID });
      }
      if (url === `/api/investigations/${OTHER_ID}/feedback`) {
        return jsonResponse(null);
      }
      if (url !== FEEDBACK_URL) {
        return jsonResponse({}, 404);
      }
      if (init.method !== "PUT") {
        return jsonResponse(stored === null ? null : savedFeedback(stored));
      }
      // Each save is stored when its response is released, in whatever order that happens.
      const rating = JSON.parse(init.body as string).rating;
      inFlight += 1;
      mostInFlight = Math.max(mostInFlight, inFlight);
      return new Promise<Response>((resolve) => {
        commits.push(() => {
          stored = rating;
          inFlight -= 1;
          resolve(jsonResponse(savedFeedback(rating)));
        });
      });
    });
    const router = renderAt();
    await screen.findByRole("region", { name: "Diagnosis" });
    await waitFor(() =>
      expect(screen.getByRole("group", { name: "Rate accuracy:" })).toHaveAttribute(
        "aria-busy",
        "false",
      ),
    );

    // Starts saving Correct, opens another investigation, and returns before the save finishes.
    await userEvent.click(ratingGroup().getByRole("button", { name: "Correct" }));
    await act(() => router.navigate(`/investigations/${OTHER_ID}`));
    // The other investigation's page replaces this one, unmounting its rating controls.
    await waitFor(() =>
      expect(screen.getByRole("navigation", { name: "Breadcrumb" })).toHaveTextContent("55555555"),
    );
    await act(() => router.navigate(`/investigations/${ID}`));
    await screen.findByRole("region", { name: "Diagnosis" });

    // The save in progress is shown, and no other save starts until it settles.
    expect(pressed()).toEqual(["Correct"]);
    expect(screen.getByRole("group", { name: "Rate accuracy:" })).toHaveAttribute(
      "aria-busy",
      "true",
    );
    await userEvent.click(ratingGroup().getByRole("button", { name: "Incorrect" }));
    expect(saves(fetchMock)).toHaveLength(1);

    await act(async () => commits.shift()!());

    // The rating the server kept is loaded once the save settles.
    await waitFor(() =>
      expect(screen.getByRole("group", { name: "Rate accuracy:" })).toHaveAttribute(
        "aria-busy",
        "false",
      ),
    );
    expect(stored).toBe("correct");
    expect(pressed()).toEqual(["Correct"]);

    await userEvent.click(ratingGroup().getByRole("button", { name: "Incorrect" }));
    await act(async () => commits.shift()!());

    await waitFor(() => expect(pressed()).toEqual(["Incorrect"]));
    expect(stored).toBe("incorrect");
    expect(saves(fetchMock).map((save) => save.body.rating)).toEqual(["correct", "incorrect"]);
    expect(mostInFlight).toBe(1);

    // Opening the investigation again shows the same rating the server kept.
    cleanup();
    renderAt();
    await screen.findByRole("region", { name: "Diagnosis" });
    await waitFor(() =>
      expect(screen.getByRole("group", { name: "Rate accuracy:" })).toHaveAttribute(
        "aria-busy",
        "false",
      ),
    );
    expect(pressed()).toEqual(["Incorrect"]);
  });

  it.each([
    ["running", RUNNING],
    ["failed", { ...COMPLETED, status: "failed", diagnosis: null }],
  ])("offers no rating for a %s investigation", async (_status, investigation) => {
    const fetchMock = mockApi(
      undefined,
      detailResponse(() => jsonResponse(investigation)),
    );

    renderAt();
    await screen.findByRole("tablist");

    expect(screen.queryByRole("group", { name: "Rate accuracy:" })).not.toBeInTheDocument();
    expect(fetchMock.mock.calls.some(([url]) => url === FEEDBACK_URL)).toBe(false);
  });
});

/** The labels of the fields next to the diagnosis, such as its confidence. */
function diagnosisFieldLabels(): string[] {
  return section("Diagnosis")
    .getAllByRole("term")
    .map((term) => term.textContent ?? "");
}

/** Engineers see review outcomes in plain words, never the term "semantic validation". */
function expectNoValidationJargon() {
  expect(document.body).not.toHaveTextContent(/semantic|validat/i);
}

const REVIEW_UNAVAILABLE =
  "Review unavailable. The diagnosis could not be independently reviewed. Check the supporting evidence before relying on it.";

const INSUFFICIENT: Diagnosis = {
  ...DIAGNOSIS,
  confidence: "insufficient_evidence",
  confidence_label: "Insufficient evidence",
  root_cause: null,
  verified_facts: [],
  hypotheses: [],
  next_steps: [],
  escalation: { recommended: false, reason: null },
  supporting_evidence: [],
};

const UNSUCCESSFUL: InvestigationDetail = {
  ...COMPLETED,
  status: "failed",
  diagnosis: null,
  validation_outcome: "unsuccessful",
};

const UNSUCCESSFUL_MESSAGE =
  "The diagnosis did not pass review. You can still explore the collected evidence on the Findings & Evidence tab.";

describe("investigation diagnosis review", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("shows an accepted diagnosis with only its confidence and escalation", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...COMPLETED, validation_outcome: "accepted" })),
    );

    renderAt();

    await screen.findByRole("region", { name: "Diagnosis" });
    expect(diagnosisFieldLabels()).toEqual(["Confidence", "Escalation"]);
    expect(section("Diagnosis").getByText("Moderate")).toBeVisible();
    expect(screen.queryByRole("region", { name: "Review unavailable" })).not.toBeInTheDocument();
    expectNoValidationJargon();

    await openTab("Findings & Evidence");
    expect(section("Findings").getByText(/Authentication failed 42 times/)).toBeVisible();
    expect(screen.queryByRole("region", { name: "Review unavailable" })).not.toBeInTheDocument();
  });

  it("presents findings neutrally as statements with evidence references", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...COMPLETED, validation_outcome: "accepted" })),
    );

    renderAt();
    await screen.findByRole("region", { name: "Diagnosis" });
    await openTab("Findings & Evidence");

    const findings = screen.getByRole("region", { name: "Findings" });
    expect(within(findings).getByRole("heading", { level: 2 })).toHaveTextContent(
      /^Findings \(1\)$/,
    );
    expect(
      within(findings).getByText("Statements with supporting evidence references."),
    ).toBeVisible();
    // Green is reserved for verified conclusions, which a finding is not shown as.
    expect(findings.querySelector(".text-success")).toBeNull();
    expect(screen.queryByText(/verified findings/i)).not.toBeInTheDocument();
  });

  it("warns that an unreviewed diagnosis could not be reviewed, on both tabs", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...COMPLETED, validation_outcome: "unavailable" })),
    );

    renderAt();

    const overview = within(await screen.findByRole("tabpanel", { name: "Overview" }));
    const notice = overview.getByRole("region", { name: "Review unavailable" });
    expect(notice).toBeVisible();
    expect(notice).toHaveTextContent(REVIEW_UNAVAILABLE);
    // The warning comes before the diagnosis it qualifies.
    const card = overview.getByRole("region", { name: "Diagnosis" });
    expect(notice.compareDocumentPosition(card) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(within(card).getByText(/The rotated API key was revoked/)).toBeVisible();
    // The review does not change the diagnosis's confidence, and adds no field to the card.
    expect(diagnosisFieldLabels()).toEqual(["Confidence", "Escalation"]);
    expect(within(card).getByText("Moderate")).toBeVisible();
    expectNoValidationJargon();

    await openTab("Findings & Evidence");
    const findings = within(screen.getByRole("tabpanel", { name: "Findings & Evidence" }));
    const findingsNotice = findings.getByRole("region", { name: "Review unavailable" });
    expect(findingsNotice).toBeVisible();
    expect(findingsNotice).toHaveTextContent(REVIEW_UNAVAILABLE);
    expect(findings.getByRole("region", { name: "Findings" })).toBeVisible();
    expectNoValidationJargon();
  });

  it("repeats the review warning above evidence opened from a citation and scrolls both into view", async () => {
    // jsdom has no layout; record what the page asks the browser to scroll into view.
    const scrolled: Element[] = [];
    Element.prototype.scrollIntoView = function (this: Element) {
      scrolled.push(this);
    };
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...COMPLETED, validation_outcome: "unavailable" })),
    );

    try {
      renderAt(`/investigations/${ID}#evidence-${KEYS_EVIDENCE}`);

      const tab = await screen.findByRole("tab", { name: "Findings & Evidence" });
      expect(tab).toHaveAttribute("aria-selected", "true");
      const row = document.getElementById(`evidence-${KEYS_EVIDENCE}`) as HTMLDetailsElement;
      await waitFor(() => expect(row.open).toBe(true));
      expect(row.querySelector("summary")).toHaveFocus();

      const panel = within(screen.getByRole("tabpanel", { name: "Findings & Evidence" }));
      const [top, repeated] = panel.getAllByRole("region", { name: "Review unavailable" });
      expect(top).toBeVisible();
      expect(repeated).toHaveTextContent(REVIEW_UNAVAILABLE);
      // The repeated warning sits directly above the opened evidence, and both are scrolled to.
      const item = row.closest("li")!;
      expect(repeated.parentElement).toBe(item);
      expect(repeated.nextElementSibling).toBe(row);
      expect(scrolled).toEqual([item]);
      expectNoValidationJargon();

      // Other evidence, and the evidence once the engineer leaves the tab, has no repeated warning.
      expect(
        item.parentElement!.querySelectorAll('[aria-label="Review unavailable"]'),
      ).toHaveLength(1);
      await openTab("Overview");
      await openTab("Findings & Evidence");
      expect(panel.getAllByRole("region", { name: "Review unavailable" })).toEqual([top]);
    } finally {
      delete (Element.prototype as Partial<Element>).scrollIntoView;
    }
  });

  it("does not repeat a review warning above evidence opened from a citation of a reviewed diagnosis", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...COMPLETED, validation_outcome: "accepted" })),
    );

    renderAt(`/investigations/${ID}#evidence-${KEYS_EVIDENCE}`);

    await screen.findByRole("tab", { name: "Findings & Evidence" });
    const row = document.getElementById(`evidence-${KEYS_EVIDENCE}`) as HTMLDetailsElement;
    await waitFor(() => expect(row.open).toBe(true));
    expect(row.querySelector("summary")).toHaveFocus();
    expect(screen.queryByRole("region", { name: "Review unavailable" })).not.toBeInTheDocument();
  });

  it("explains that no reliable diagnosis was found and keeps the evidence", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse(UNSUCCESSFUL)),
    );

    renderAt();

    const message = await screen.findByRole("region", { name: "No reliable diagnosis" });
    expect(within(message).getByText(UNSUCCESSFUL_MESSAGE)).toBeVisible();
    expect(within(message).getByRole("link", { name: "New investigation" })).toHaveAttribute(
      "href",
      "/investigations/new",
    );
    expect(titleRow()).toHaveTextContent("Failed");
    expect(screen.queryByRole("region", { name: "Investigation failed" })).not.toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Diagnosis" })).not.toBeInTheDocument();
    // A failed investigation is not rated: it has no diagnosis.
    expect(screen.queryByRole("group", { name: "Rate accuracy:" })).not.toBeInTheDocument();
    expectNoValidationJargon();

    await openTab("Findings & Evidence");
    expect(screen.getByRole("region", { name: "Findings" })).toHaveTextContent(
      "No findings are shown because the diagnosis did not pass review.",
    );
    expect(screen.queryByRole("region", { name: "Hypotheses" })).not.toBeInTheDocument();
    act(() => FakeEventSource.latest().open());
    emit("evidence", KEYS_EVENT);
    emit("end", { status: "failed", updated_at: UNSUCCESSFUL.updated_at });
    expect(collectedRows()).toHaveLength(1);
    expect(section("All collected evidence").getByText(KEYS_EVIDENCE_SUMMARY)).toBeInTheDocument();
    expectNoValidationJargon();
  });

  it("never shows a diagnosis returned with an unsuccessful review", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...UNSUCCESSFUL, diagnosis: DIAGNOSIS })),
    );

    renderAt();

    await screen.findByRole("region", { name: "No reliable diagnosis" });
    expect(screen.queryByRole("region", { name: "Diagnosis" })).not.toBeInTheDocument();
    expect(screen.queryByText(/The rotated API key was revoked/)).not.toBeInTheDocument();

    await openTab("Findings & Evidence");
    expect(screen.queryByText(/Authentication failed 42 times/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Some clients cache the old key/)).not.toBeInTheDocument();
  });

  it("explains an unsuccessful review once an investigation the stream reported failed is loaded again", async () => {
    const { setInvestigation } = await renderRunning();
    setInvestigation(UNSUCCESSFUL);

    emit("end", { status: "failed", updated_at: UNSUCCESSFUL.updated_at });

    const message = await screen.findByRole("region", { name: "No reliable diagnosis" });
    expect(within(message).getByText(UNSUCCESSFUL_MESSAGE)).toBeVisible();
    expect(screen.queryByRole("region", { name: "Investigation failed" })).not.toBeInTheDocument();
  });

  it("warns that the review was unavailable once a completed investigation is loaded again", async () => {
    const { setInvestigation } = await renderRunning();
    setInvestigation({ ...COMPLETED, validation_outcome: "unavailable" });

    emit("end", { status: "completed", updated_at: COMPLETED.updated_at });

    expect(await screen.findByRole("region", { name: "Review unavailable" })).toHaveTextContent(
      REVIEW_UNAVAILABLE,
    );
  });

  it("keeps the insufficient-evidence presentation when no review was required", async () => {
    mockApi(
      undefined,
      detailResponse(() =>
        jsonResponse({ ...COMPLETED, diagnosis: INSUFFICIENT, validation_outcome: "not_required" }),
      ),
    );

    renderAt();

    const diagnosis = within(await screen.findByRole("region", { name: "Diagnosis" }));
    expect(
      diagnosis.getByText("No root cause could be established from the available evidence."),
    ).toBeVisible();
    expect(diagnosis.getByText("Insufficient evidence")).toBeVisible();
    expect(diagnosisFieldLabels()).toEqual(["Confidence", "Escalation"]);
    expect(screen.queryByRole("region", { name: "Review unavailable" })).not.toBeInTheDocument();
    expectNoValidationJargon();

    await openTab("Findings & Evidence");
    expect(section("Findings").getByText("No findings were reported.")).toBeVisible();
    expect(screen.queryByRole("region", { name: "Review unavailable" })).not.toBeInTheDocument();
  });

  it("shows a historical diagnosis without implying that it was reviewed", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...COMPLETED, validation_outcome: null })),
    );

    renderAt();

    const diagnosis = within(await screen.findByRole("region", { name: "Diagnosis" }));
    expect(diagnosis.getByText(/The rotated API key was revoked/)).toBeVisible();
    expect(diagnosisFieldLabels()).toEqual(["Confidence", "Escalation"]);
    expect(screen.queryByRole("region", { name: "Review unavailable" })).not.toBeInTheDocument();
    expect(screen.queryByText(/review/i)).not.toBeInTheDocument();
    expectNoValidationJargon();
    // A historical diagnosis can still be rated.
    expect(screen.getByRole("group", { name: "Rate accuracy:" })).toBeInTheDocument();

    await openTab("Findings & Evidence");
    expect(section("Findings").getByText(/Authentication failed 42 times/)).toBeVisible();
    expect(screen.queryByText(/review/i)).not.toBeInTheDocument();
  });

  it("explains a historical failed investigation as before", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...UNSUCCESSFUL, validation_outcome: null })),
    );

    renderAt();

    const failed = within(await screen.findByRole("region", { name: "Investigation failed" }));
    expect(failed.getByText(/stopped before producing a diagnosis/)).toBeVisible();
    expect(screen.queryByText(/review/i)).not.toBeInTheDocument();
  });

  it("can still rate a diagnosis whose review was unavailable", async () => {
    mockApi(
      undefined,
      detailResponse(() => jsonResponse({ ...COMPLETED, validation_outcome: "unavailable" })),
    );

    renderAt();

    await screen.findByRole("region", { name: "Review unavailable" });
    expect(screen.getByRole("group", { name: "Rate accuracy:" })).toBeInTheDocument();
  });
});
