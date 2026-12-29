import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { REQUEST_TIMEOUT_MS } from "../demo/requests";
import { CUSTOMER_ISOLATION_INVESTIGATIONS } from "../demo/scenarios";
import { routes } from "../routes";
import { jsonResponse, mockApi } from "../test/session";

const { authorized, restricted } = CUSTOMER_ISOLATION_INVESTIGATIONS;
const RESTRICTED_TEXT = "Shipment webhooks are delivered twice to the restricted customer.";

type Answer = (signal: AbortSignal) => Response | Promise<Response>;

/** A `200` whose body never finishes arriving; its read fails once the request aborts. */
const stalled: Answer = (signal) =>
  new Response(
    new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('{"id": '));
        signal.addEventListener("abort", () => controller.error(signal.reason), { once: true });
      },
    }),
    { status: 200 },
  );

const available: Answer = () => jsonResponse({ status: "available" });
const allowed: Answer = () =>
  jsonResponse({ id: authorized.id, customer_reference: "CUST-1001", status: "completed" });
const notFound: Answer = () => jsonResponse({ detail: "Investigation not found." }, 404);
const exposed: Answer = () =>
  jsonResponse({ id: restricted.id, problem_description: RESTRICTED_TEXT, status: "completed" });

function renderPage(
  demoAccess: Answer = available,
  authorizedAnswer: Answer = allowed,
  restrictedAnswer: Answer = notFound,
) {
  const fetchMock = mockApi(undefined, (url, init) => {
    switch (url) {
      case "/api/demo/access":
        return demoAccess(init.signal!);
      case `/api/investigations/${authorized.id}`:
        return authorizedAnswer(init.signal!);
      case `/api/investigations/${restricted.id}`:
        return restrictedAnswer(init.signal!);
      default:
        return jsonResponse({}, 404);
    }
  });
  const router = createMemoryRouter(routes, { initialEntries: ["/demo/customer-isolation"] });
  render(<RouterProvider router={router} />);
  return fetchMock;
}

async function sendRequests() {
  await userEvent.click(await screen.findByRole("button", { name: "Send requests" }));
  return screen.findByRole("button", { name: "Run again" });
}

function card(name: string) {
  return screen.getByRole("region", { name });
}

function investigationRequests(fetchMock: ReturnType<typeof mockApi>) {
  return fetchMock.mock.calls.filter(([url]) => url.startsWith("/api/investigations/"));
}

describe("customer isolation demonstration", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("introduces the demonstration as the signed-in engineer without sending requests", async () => {
    const fetchMock = renderPage();

    expect(
      await screen.findByRole("heading", { level: 1, name: "Customer isolation" }),
    ).toBeInTheDocument();
    expect(await screen.findByText(/use your authenticated session as/)).toHaveTextContent(
      "Alice Moreau",
    );
    expect(card("Assigned customer")).toHaveTextContent("Not sent yet");
    expect(card("Unassigned customer")).toHaveTextContent("Not sent yet");
    expect(investigationRequests(fetchMock)).toEqual([]);
    // Internal identifiers are not shown.
    expect(document.body).not.toHaveTextContent(authorized.id);
    expect(document.body).not.toHaveTextContent(restricted.id);
  });

  it("shows the allowed and denied requests side by side and the expected outcomes", async () => {
    const fetchMock = renderPage();

    await sendRequests();

    const allowedCard = card("Assigned customer");
    expect(allowedCard).toHaveTextContent(authorized.customerName);
    expect(within(allowedCard).getByText("Access allowed")).toBeInTheDocument();
    expect(allowedCard).toHaveTextContent("Expected status200 OK");
    expect(allowedCard).toHaveTextContent("Actual status200 OK");
    expect(allowedCard).toHaveTextContent("Status matches the expected status.");
    expect(allowedCard).toHaveTextContent("Response is the requested investigation.");
    const deniedCard = card("Unassigned customer");
    expect(deniedCard).toHaveTextContent(restricted.customerName);
    expect(within(deniedCard).getByText("Expected 404")).toBeInTheDocument();
    expect(deniedCard).toHaveTextContent("Actual status404 Not Found");
    expect(deniedCard).toHaveTextContent("Status matches the expected status.");
    expect(deniedCard).toHaveTextContent("The page did not read the response body.");
    expect(screen.getByRole("status")).toHaveTextContent(
      "Expected authorization outcomes observed",
    );
    expect(screen.getByRole("status")).toHaveTextContent(/relies on the prepared demo data/);
    expect(investigationRequests(fetchMock)).toHaveLength(2);
    expect(screen.getByRole("heading", { name: "Why the backend returns 404" })).toBeVisible();
  });

  it("reports a restricted success status as not denied and never shows its body", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    renderPage(available, allowed, exposed);

    await sendRequests();

    const deniedCard = card("Unassigned customer");
    expect(within(deniedCard).getByText("Not denied")).toBeInTheDocument();
    expect(deniedCard).toHaveTextContent("Actual status200 OK");
    expect(deniedCard).toHaveTextContent("Status does not match the expected status.");
    expect(deniedCard).toHaveTextContent("The page did not read the response body.");
    expect(screen.getByRole("status")).toHaveTextContent("Restricted request was not denied");
    expect(screen.queryByText("Expected authorization outcomes observed")).not.toBeInTheDocument();
    expect(document.body).not.toHaveTextContent(RESTRICTED_TEXT);
  });

  it("separates a matching status from a response that is not the requested investigation", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    renderPage(available, () => jsonResponse({ id: restricted.id, status: "completed" }));

    await sendRequests();

    const allowedCard = card("Assigned customer");
    expect(within(allowedCard).getByText("Unexpected response")).toBeInTheDocument();
    expect(allowedCard).toHaveTextContent("Status matches the expected status.");
    expect(allowedCard).toHaveTextContent("Response is not the requested investigation.");
    expect(screen.getByRole("status")).toHaveTextContent("Expected outcomes not observed");
  });

  it("shows no discard note when no restricted response was received", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    renderPage(available, allowed, () => Promise.reject(new TypeError("Failed to fetch")));

    await sendRequests();

    const deniedCard = card("Unassigned customer");
    expect(within(deniedCard).getAllByText("No response")).toHaveLength(2);
    expect(deniedCard).toHaveTextContent("No status was received.");
    expect(deniedCard).not.toHaveTextContent("did not read the response body");
  });

  it("shows the received status when the assigned response body times out", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      vi.spyOn(console, "warn").mockImplementation(() => {});
      renderPage(available, stalled);
      await userEvent.click(await screen.findByRole("button", { name: "Send requests" }));
      await screen.findByRole("button", { name: "Sending requests…" });

      await vi.advanceTimersByTimeAsync(REQUEST_TIMEOUT_MS);

      await screen.findByRole("button", { name: "Run again" });
      const allowedCard = card("Assigned customer");
      expect(within(allowedCard).getByText("Response incomplete")).toBeInTheDocument();
      expect(allowedCard).toHaveTextContent("Actual status200 OK");
      expect(allowedCard).toHaveTextContent("Status matches the expected status.");
      expect(allowedCard).toHaveTextContent("The response body did not arrive in time.");
      expect(screen.getByRole("status")).toHaveTextContent("Expected outcomes not observed");
    } finally {
      vi.useRealTimers();
    }
  });

  it("stops reading the assigned response when the page is left", async () => {
    const consoleError = vi.spyOn(console, "error");
    const fetchMock = renderPage(available, stalled);
    await userEvent.click(await screen.findByRole("button", { name: "Send requests" }));
    await screen.findByRole("button", { name: "Sending requests…" });
    const [, init] = investigationRequests(fetchMock)[0] as unknown as [string, RequestInit];

    await userEvent.click(screen.getByRole("link", { name: "Back to Demo mode" }));

    expect(await screen.findByRole("heading", { level: 1, name: "Demo mode" })).toBeVisible();
    await waitFor(() => expect(init.signal!.aborted).toBe(true));
    expect(investigationRequests(fetchMock)).toHaveLength(1);
    expect(consoleError).not.toHaveBeenCalled();
  });

  it.each([
    ["the assigned request is not found", notFound, notFound],
    ["the restricted request is forbidden", allowed, () => jsonResponse({}, 403)],
    ["the API fails", () => jsonResponse({}, 500), () => jsonResponse({}, 500)],
    [
      "the API is unreachable",
      () => Promise.reject(new TypeError("Failed to fetch")),
      () => Promise.reject(new TypeError("Failed to fetch")),
    ],
  ])(
    "does not report the expected outcomes when %s",
    async (_case, authorizedAnswer, restrictedAnswer) => {
      vi.spyOn(console, "warn").mockImplementation(() => {});
      renderPage(available, authorizedAnswer, restrictedAnswer);

      await sendRequests();

      expect(screen.getByRole("status")).toHaveTextContent("Expected outcomes not observed");
      expect(
        screen.queryByText("Expected authorization outcomes observed"),
      ).not.toBeInTheDocument();
    },
  );

  it("sends new requests when run again", async () => {
    const fetchMock = renderPage();

    await userEvent.click(await sendRequests());
    await screen.findByRole("button", { name: "Run again" });

    expect(investigationRequests(fetchMock)).toHaveLength(4);
  });

  it.each([
    [
      "an ordinary engineer",
      () => jsonResponse({ detail: "Demo Mode requires a demo operator." }, 403),
      "Your account is not authorized to run demonstrations.",
    ],
    [
      "a disabled environment",
      () => jsonResponse({ detail: "Not Found" }, 404),
      "Demo mode is not enabled in this environment.",
    ],
  ])("offers nothing to run for %s", async (_case, demoAccess, notice) => {
    const fetchMock = renderPage(demoAccess);

    expect(await screen.findByText(notice)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Send requests" })).not.toBeInTheDocument();
    expect(investigationRequests(fetchMock)).toEqual([]);
  });
});
