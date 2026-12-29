import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { InvestigationSummary } from "../investigations/investigations";
import { routes } from "../routes";
import { jsonResponse, mockApi } from "../test/session";

const RUNNING: InvestigationSummary = {
  id: "11111111-1111-1111-1111-111111111111",
  customer_id: "c0000000-0000-0000-0000-000000001001",
  customer_reference: "CUST-1001",
  problem_description: "API authentication failures since the key rotation",
  status: "running",
  created_by_engineer_id: "00000000-0000-0000-0000-0000000000a1",
  created_at: "2026-11-13T09:30:00Z",
  updated_at: "2026-11-13T09:31:00Z",
};

const COMPLETED: InvestigationSummary = {
  ...RUNNING,
  id: "22222222-2222-2222-2222-222222222222",
  customer_reference: "CUST-1002",
  problem_description: "Import job failing",
  status: "completed",
  created_at: "2026-11-12T15:00:00Z",
};

function isListRequest(url: string) {
  return url.startsWith("/api/investigations?");
}

function listResponse(investigations: InvestigationSummary[]) {
  return (url: string) =>
    isListRequest(url) ? jsonResponse(investigations) : jsonResponse({}, 404);
}

function listRequests(fetchMock: ReturnType<typeof mockApi>) {
  return fetchMock.mock.calls.map(([url]) => url).filter(isListRequest);
}

function renderAt(path: string) {
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  render(<RouterProvider router={router} />);
  return router;
}

function statusFilter() {
  return screen.getByRole("navigation", { name: "Filter by status" });
}

describe("investigation list", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("lists investigations with customer, summary, status, and date", async () => {
    const fetchMock = mockApi(undefined, listResponse([RUNNING, COMPLETED]));

    renderAt("/investigations");

    const list = await screen.findByRole("list", { name: "Investigations" });
    const rows = within(list).getAllByRole("listitem");
    expect(rows).toHaveLength(2);
    expect(rows[0]).toHaveTextContent(RUNNING.problem_description);
    expect(rows[0]).toHaveTextContent("CUST-1001");
    expect(rows[0]).toHaveTextContent("In progress");
    expect(within(rows[0]).getByRole("time")).toHaveAttribute("datetime", RUNNING.created_at);
    // The UUID is shortened for display; the full UUID stays available to assistive technology.
    expect(within(rows[0]).getByText("11111111")).toHaveAttribute("aria-hidden", "true");
    expect(within(rows[0]).getByText(`Investigation ${RUNNING.id}`)).toBeInTheDocument();
    expect(within(rows[0]).getByRole("link")).toHaveAttribute(
      "href",
      `/investigations/${RUNNING.id}`,
    );
    expect(rows[1]).toHaveTextContent("Import job failing");
    expect(rows[1]).toHaveTextContent("Completed");
    expect(listRequests(fetchMock)).toEqual(["/api/investigations?limit=50"]);
  });

  it("shows a loading state until the list arrives", async () => {
    let respond: (response: Response) => void = () => {};
    mockApi(undefined, (url) =>
      isListRequest(url)
        ? new Promise<Response>((resolve) => {
            respond = resolve;
          })
        : jsonResponse({}, 404),
    );

    renderAt("/investigations");

    expect(await screen.findByText("Loading investigations…")).toBeInTheDocument();
    respond(jsonResponse([RUNNING]));
    expect(await screen.findByRole("list", { name: "Investigations" })).toBeInTheDocument();
    expect(screen.queryByText("Loading investigations…")).not.toBeInTheDocument();
  });

  it("shows an empty state when there are no investigations", async () => {
    mockApi(undefined, listResponse([]));

    renderAt("/investigations");

    expect(await screen.findByText("No investigations found.")).toBeInTheDocument();
    expect(screen.queryByRole("list", { name: "Investigations" })).not.toBeInTheDocument();
  });

  it("shows an error and loads the list again on retry", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    let failing = true;
    mockApi(undefined, (url) => {
      if (!isListRequest(url)) {
        return jsonResponse({}, 404);
      }
      return failing ? jsonResponse({ detail: "Unavailable" }, 503) : jsonResponse([RUNNING]);
    });

    renderAt("/investigations");

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Investigations could not be loaded");
    failing = false;
    await userEvent.click(within(alert).getByRole("button", { name: "Try again" }));

    expect(await screen.findByRole("list", { name: "Investigations" })).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("returns to the login page when the session is no longer valid", async () => {
    mockApi(undefined, (url) =>
      isListRequest(url)
        ? jsonResponse({ detail: "Not authenticated." }, 401)
        : jsonResponse({}, 404),
    );

    const router = renderAt("/investigations");

    expect(await screen.findByRole("link", { name: "Sign in" })).toBeInTheDocument();
    expect(router.state.location.pathname).toBe("/login");
    expect(screen.queryByText("Investigations could not be loaded")).not.toBeInTheDocument();
  });

  it("filters by status through the API and the URL", async () => {
    const fetchMock = mockApi(undefined, listResponse([COMPLETED]));
    const router = renderAt("/investigations");
    await screen.findByRole("list", { name: "Investigations" });

    await userEvent.click(within(statusFilter()).getByRole("link", { name: "Completed" }));

    expect(router.state.location.search).toBe("?status=completed");
    expect(within(statusFilter()).getByRole("link", { name: "Completed" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    await screen.findByRole("list", { name: "Investigations" });
    expect(listRequests(fetchMock)).toEqual([
      "/api/investigations?limit=50",
      "/api/investigations?limit=50&status=completed",
    ]);
  });

  it("ignores an unknown status in the URL", async () => {
    const fetchMock = mockApi(undefined, listResponse([RUNNING]));

    renderAt("/investigations?status=bogus");

    await screen.findByRole("list", { name: "Investigations" });
    expect(listRequests(fetchMock)).toEqual(["/api/investigations?limit=50"]);
    expect(within(statusFilter()).getByRole("link", { name: "All" })).toHaveAttribute(
      "aria-current",
      "page",
    );
  });

  it("opens the investigation detail page when an investigation is selected", async () => {
    mockApi(undefined, (url) => {
      if (url === `/api/investigations/${RUNNING.id}`) {
        return jsonResponse({ ...RUNNING, diagnosis: null });
      }
      return listResponse([RUNNING])(url);
    });
    const router = renderAt("/investigations");

    await userEvent.click(await screen.findByRole("link", { name: /API authentication failures/ }));

    expect(router.state.location.pathname).toBe(`/investigations/${RUNNING.id}`);
    expect(
      await screen.findByRole("region", { name: "Investigation in progress" }),
    ).toBeInTheDocument();
  });
});

const REFRESH_INTERVAL_MS = 3000;

function setVisibility(state: DocumentVisibilityState) {
  vi.spyOn(document, "visibilityState", "get").mockReturnValue(state);
  act(() => {
    document.dispatchEvent(new Event("visibilitychange"));
  });
}

async function advanceTime(ms: number) {
  await act(() => vi.advanceTimersByTimeAsync(ms));
}

function investigationRow() {
  const list = screen.getByRole("list", { name: "Investigations" });
  return within(list).getAllByRole("listitem")[0];
}

interface PendingListRequest {
  url: string;
  signal: AbortSignal | null | undefined;
  respond: (response: Response) => void;
}

/**
 * Holds every list request until the test responds to it. Like a server that ignores cancellation,
 * the stub resolves aborted requests too, so it exposes late responses.
 */
function mockPendingList() {
  const requests: PendingListRequest[] = [];
  const fetchMock = mockApi(undefined, (url, init) => {
    if (!isListRequest(url)) {
      return jsonResponse({}, 404);
    }
    return new Promise<Response>((resolve) => {
      requests.push({ url, signal: init.signal, respond: resolve });
    });
  });
  return { fetchMock, requests };
}

async function respond(request: PendingListRequest, response: Response) {
  await act(async () => request.respond(response));
}

describe("investigation list refresh", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("refreshes statuses every few seconds while keeping the status filter", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let current = RUNNING;
    const fetchMock = mockApi(undefined, (url) => listResponse([current])(url));
    renderAt("/investigations?status=running");
    await screen.findByRole("list", { name: "Investigations" });
    expect(investigationRow()).toHaveTextContent("In progress");

    current = { ...RUNNING, status: "completed" };
    await advanceTime(REFRESH_INTERVAL_MS);

    expect(investigationRow()).toHaveTextContent("Completed");
    expect(screen.queryByText("Loading investigations…")).not.toBeInTheDocument();
    expect(listRequests(fetchMock)).toEqual([
      "/api/investigations?limit=50&status=running",
      "/api/investigations?limit=50&status=running",
    ]);
    expect(within(statusFilter()).getByRole("link", { name: "In progress" })).toHaveAttribute(
      "aria-current",
      "page",
    );
  });

  it("keeps the list when a refresh fails and recovers on the next refresh", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.spyOn(console, "error").mockImplementation(() => {});
    let response = () => jsonResponse([RUNNING]);
    mockApi(undefined, (url) => (isListRequest(url) ? response() : jsonResponse({}, 404)));
    renderAt("/investigations");
    await screen.findByRole("list", { name: "Investigations" });

    response = () => jsonResponse({ detail: "Unavailable" }, 503);
    await advanceTime(REFRESH_INTERVAL_MS);

    expect(investigationRow()).toHaveTextContent("In progress");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();

    response = () => jsonResponse([{ ...RUNNING, status: "failed" }]);
    await advanceTime(REFRESH_INTERVAL_MS);

    expect(investigationRow()).toHaveTextContent("Failed");
  });

  it("does not start a refresh while a request is still in flight", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let respond: (response: Response) => void = () => {};
    let requests = 0;
    const fetchMock = mockApi(undefined, (url) => {
      if (!isListRequest(url)) {
        return jsonResponse({}, 404);
      }
      requests += 1;
      if (requests === 1) {
        return jsonResponse([RUNNING]);
      }
      return new Promise<Response>((resolve) => {
        respond = resolve;
      });
    });
    renderAt("/investigations");
    await screen.findByRole("list", { name: "Investigations" });

    await advanceTime(REFRESH_INTERVAL_MS * 3);
    setVisibility("visible");

    expect(listRequests(fetchMock)).toHaveLength(2);
    await act(async () => respond(jsonResponse([COMPLETED])));
    expect(investigationRow()).toHaveTextContent("Completed");
  });

  it("stops refreshing while hidden and refreshes as soon as it is visible again", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let current = RUNNING;
    const fetchMock = mockApi(undefined, (url) => listResponse([current])(url));
    renderAt("/investigations");
    await screen.findByRole("list", { name: "Investigations" });

    setVisibility("hidden");
    await advanceTime(REFRESH_INTERVAL_MS * 3);
    expect(listRequests(fetchMock)).toHaveLength(1);

    current = { ...RUNNING, status: "completed" };
    setVisibility("visible");

    await waitFor(() => expect(investigationRow()).toHaveTextContent("Completed"));
    expect(listRequests(fetchMock)).toHaveLength(2);
    await advanceTime(REFRESH_INTERVAL_MS);
    expect(listRequests(fetchMock)).toHaveLength(3);
  });

  it("stops refreshing when the list is unmounted", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const fetchMock = mockApi(undefined, listResponse([RUNNING]));
    const router = createMemoryRouter(routes, { initialEntries: ["/investigations"] });
    const { unmount } = render(<RouterProvider router={router} />);
    await screen.findByRole("list", { name: "Investigations" });

    unmount();
    await advanceTime(REFRESH_INTERVAL_MS * 3);

    expect(listRequests(fetchMock)).toHaveLength(1);
  });

  it("starts the next refresh 3 seconds after the previous request completes", async () => {
    vi.useFakeTimers();
    const { fetchMock, requests } = mockPendingList();
    renderAt("/investigations");
    await vi.waitFor(() => expect(requests).toHaveLength(1));
    await respond(requests[0], jsonResponse([RUNNING]));

    await advanceTime(REFRESH_INTERVAL_MS);
    expect(requests).toHaveLength(2);
    // A slow request delays the next refresh rather than overlapping with it.
    await advanceTime(REFRESH_INTERVAL_MS * 2);
    await respond(requests[1], jsonResponse([RUNNING]));

    await advanceTime(REFRESH_INTERVAL_MS - 1);
    expect(listRequests(fetchMock)).toHaveLength(2);
    await advanceTime(1);
    expect(listRequests(fetchMock)).toHaveLength(3);
  });

  it("ignores a late response for the previous filter", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const { fetchMock, requests } = mockPendingList();
    const router = renderAt("/investigations");
    await vi.waitFor(() => expect(requests).toHaveLength(1));

    await act(() => router.navigate("/investigations?status=completed"));
    await vi.waitFor(() => expect(requests).toHaveLength(2));
    expect(requests[0].signal?.aborted).toBe(true);
    await respond(requests[1], jsonResponse([COMPLETED]));
    await respond(requests[0], jsonResponse([RUNNING]));

    expect(investigationRow()).toHaveTextContent("Import job failing");
    await advanceTime(REFRESH_INTERVAL_MS);
    expect(listRequests(fetchMock)).toEqual([
      "/api/investigations?limit=50",
      "/api/investigations?limit=50&status=completed",
      "/api/investigations?limit=50&status=completed",
    ]);
  });

  it("ignores a late response from before a retry", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.spyOn(console, "error").mockImplementation(() => {});
    const { fetchMock, requests } = mockPendingList();
    renderAt("/investigations");
    await vi.waitFor(() => expect(requests).toHaveLength(1));
    await respond(requests[0], jsonResponse({ detail: "Unavailable" }, 503));
    const alert = await screen.findByRole("alert");
    await advanceTime(REFRESH_INTERVAL_MS);
    expect(requests).toHaveLength(2);

    act(() => within(alert).getByRole("button", { name: "Try again" }).click());
    await vi.waitFor(() => expect(requests).toHaveLength(3));
    expect(requests[1].signal?.aborted).toBe(true);
    await respond(requests[2], jsonResponse([RUNNING]));
    await respond(requests[1], jsonResponse([COMPLETED]));

    expect(investigationRow()).toHaveTextContent("In progress");
    await advanceTime(REFRESH_INTERVAL_MS);
    expect(listRequests(fetchMock)).toHaveLength(4);
  });

  it("does not refresh after a request completes once the list is unmounted", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const { fetchMock, requests } = mockPendingList();
    const router = createMemoryRouter(routes, { initialEntries: ["/investigations"] });
    const { unmount } = render(<RouterProvider router={router} />);
    await vi.waitFor(() => expect(requests).toHaveLength(1));

    unmount();
    expect(requests[0].signal?.aborted).toBe(true);
    await respond(requests[0], jsonResponse([RUNNING]));
    await advanceTime(REFRESH_INTERVAL_MS * 3);

    expect(listRequests(fetchMock)).toHaveLength(1);
  });

  it("recovers automatically after the first load fails", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.spyOn(console, "error").mockImplementation(() => {});
    let failing = true;
    mockApi(undefined, (url) => {
      if (!isListRequest(url)) {
        return jsonResponse({}, 404);
      }
      return failing ? jsonResponse({ detail: "Unavailable" }, 503) : jsonResponse([RUNNING]);
    });
    renderAt("/investigations");
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Investigations could not be loaded",
    );

    failing = false;
    await advanceTime(REFRESH_INTERVAL_MS);

    expect(investigationRow()).toHaveTextContent("In progress");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("returns to the login page and stops refreshing when a refresh is unauthorized", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let response = () => jsonResponse([RUNNING]);
    const fetchMock = mockApi(undefined, (url) =>
      isListRequest(url) ? response() : jsonResponse({}, 404),
    );
    const router = renderAt("/investigations");
    await screen.findByRole("list", { name: "Investigations" });

    response = () => jsonResponse({ detail: "Not authenticated." }, 401);
    await advanceTime(REFRESH_INTERVAL_MS);

    expect(await screen.findByRole("link", { name: "Sign in" })).toBeInTheDocument();
    expect(router.state.location.pathname).toBe("/login");
    await advanceTime(REFRESH_INTERVAL_MS * 3);
    expect(listRequests(fetchMock)).toHaveLength(2);
  });
});
