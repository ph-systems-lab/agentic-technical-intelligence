import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider, type RouteObject } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SSE_REPLAY_SCENARIO, WORKER_RECOVERY_SCENARIO } from "../demo/scenarios";
import { routes } from "../routes";
import { ALICE_SESSION, jsonResponse, mockApi } from "../test/session";

const DEMONSTRATION_TITLES = [
  "AI investigation",
  "Worker recovery",
  "SSE reconnection",
  "Customer isolation",
];

/** Renders the Demo Mode page with `GET /api/demo/access` answered by `demoAccess`. */
function renderDemoMode(demoAccess: () => Response | Promise<Response>) {
  const fetchMock = mockApi(undefined, (url) =>
    url === "/api/demo/access" ? demoAccess() : jsonResponse({}, 404),
  );
  const router = createMemoryRouter(routes, { initialEntries: ["/demo"] });
  render(<RouterProvider router={router} />);
  return fetchMock;
}

const available = () => jsonResponse({ status: "available" });

function mainNav() {
  // The sidebar and the mobile header both render the main navigation; jsdom applies no CSS.
  return screen.getAllByRole("navigation", { name: "Main" })[0];
}

describe("demo mode landing page", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("lists the four demonstrations in order with a description each", async () => {
    renderDemoMode(available);

    expect(await screen.findByRole("heading", { level: 1, name: "Demo mode" })).toBeInTheDocument();
    const list = screen.getByRole("list", { name: "Demonstrations" });
    const rows = within(list).getAllByRole("listitem");
    expect(rows.map((row) => within(row).getByRole("heading", { level: 2 }).textContent)).toEqual(
      DEMONSTRATION_TITLES,
    );
    for (const row of rows) {
      expect(within(row).getByRole("paragraph")).not.toBeEmptyDOMElement();
    }
  });

  it("lets a demo operator run every demonstration", async () => {
    const notice = "Demo mode is enabled for your account.";
    renderDemoMode(available);

    const list = await screen.findByRole("list", { name: "Demonstrations" });
    expect(await screen.findByText(notice)).toBeInTheDocument();
    const links = within(list).getAllByRole("link", { name: "Run demonstration" });
    expect(links.map((link) => link.getAttribute("href"))).toEqual([
      "/demo/ai-investigation",
      "/demo/customer-isolation",
    ]);
    expect(links[0]).toHaveAccessibleDescription(`AI investigation ${notice}`);
    expect(links[1]).toHaveAccessibleDescription(`Customer isolation ${notice}`);
    const buttons = within(list).getAllByRole("button", { name: "Run demonstration" });
    expect(buttons).toHaveLength(2);
    for (const [index, button] of buttons.entries()) {
      expect(button).toBeEnabled();
      expect(button).toHaveAccessibleDescription(`${DEMONSTRATION_TITLES[index + 1]} ${notice}`);
    }
  });

  it("opens the AI investigation introduction from its row", async () => {
    renderDemoMode(available);

    const list = await screen.findByRole("list", { name: "Demonstrations" });
    fireEvent.click((await within(list).findAllByRole("link", { name: "Run demonstration" }))[0]);

    expect(
      await screen.findByRole("heading", { level: 1, name: "AI investigation" }),
    ).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "Start investigation" })).toBeEnabled();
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
    [
      "a failed check",
      () => jsonResponse({ detail: "boom" }, 500),
      "Demo mode availability could not be checked. Try again later.",
    ],
    [
      "a pending check",
      () => new Promise<Response>(() => {}),
      "Checking whether demonstrations are available…",
    ],
  ])("explains access for %s and keeps run buttons disabled", async (_case, demoAccess, notice) => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    renderDemoMode(demoAccess);

    const list = await screen.findByRole("list", { name: "Demonstrations" });
    expect(await screen.findByText(notice)).toBeInTheDocument();
    expect(within(list).queryByRole("link")).not.toBeInTheDocument();
    const buttons = within(list).getAllByRole("button", { name: "Run demonstration" });
    expect(buttons).toHaveLength(4);
    for (const [index, button] of buttons.entries()) {
      expect(button).toBeDisabled();
      expect(button).toHaveAccessibleDescription(`${DEMONSTRATION_TITLES[index]} ${notice}`);
    }
  });

  it("shows a checking notice until the API answers", async () => {
    renderDemoMode(() => new Promise<Response>(() => {}));

    expect(
      await screen.findByText("Checking whether demonstrations are available…"),
    ).toBeInTheDocument();
    expect(within(mainNav()).queryByRole("link", { name: "Demo mode" })).not.toBeInTheDocument();
  });

  it("checks demo access once and makes no other demo requests", async () => {
    const fetchMock = renderDemoMode(available);

    await screen.findByText(/Demo mode is enabled/);

    const urls = fetchMock.mock.calls.map(([url]) => url);
    expect(urls.filter((url) => url.startsWith("/api/demo"))).toEqual(["/api/demo/access"]);
  });

  it.each([
    ["a demo operator", available, true],
    ["an ordinary engineer", () => jsonResponse({}, 403), false],
    ["a disabled environment", () => jsonResponse({}, 404), false],
  ])("shows the navigation link only to %s", async (_case, demoAccess, shown) => {
    renderDemoMode(demoAccess);

    await screen.findByText(/Demo mode is|Your account/);
    const link = within(mainNav()).queryByRole("link", { name: "Demo mode" });
    expect(link !== null).toBe(shown);
  });

  it("checks access again on entering demo mode and clears the old result meanwhile", async () => {
    let answer: () => Response | Promise<Response> = available;
    const fetchMock = mockApi(undefined, (url) =>
      url === "/api/demo/access" ? answer() : jsonResponse({}, 404),
    );
    const router = createMemoryRouter(routes, { initialEntries: ["/demo"] });
    render(<RouterProvider router={router} />);
    expect(await screen.findByText(/Demo mode is enabled/)).toBeInTheDocument();
    await act(() => router.navigate("/investigations"));
    expect(await screen.findByRole("heading", { name: "Investigations" })).toBeInTheDocument();
    expect(within(mainNav()).getByRole("link", { name: "Demo mode" })).toBeInTheDocument();

    // The demo operator role is revoked; the next check is still pending.
    let respond: (response: Response) => void = () => {};
    answer = () => new Promise<Response>((resolve) => (respond = resolve));
    await act(() => router.navigate("/demo"));

    expect(
      await screen.findByText("Checking whether demonstrations are available…"),
    ).toBeInTheDocument();
    expect(within(mainNav()).queryByRole("link", { name: "Demo mode" })).not.toBeInTheDocument();

    await act(async () =>
      respond(jsonResponse({ detail: "Demo Mode requires a demo operator." }, 403)),
    );

    expect(
      await screen.findByText("Your account is not authorized to run demonstrations."),
    ).toBeInTheDocument();
    expect(within(mainNav()).queryByRole("link", { name: "Demo mode" })).not.toBeInTheDocument();
    const urls = fetchMock.mock.calls.map(([url]) => url);
    expect(urls.filter((url) => url === "/api/demo/access")).toHaveLength(2);
  });

  it("recovers from a failed check when the engineer tries again", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    let answer = () => jsonResponse({ detail: "Service unavailable" }, 503);
    renderDemoMode(() => answer());

    const tryAgain = await screen.findByRole("button", { name: "Try again" });
    expect(
      screen.getByText("Demo mode availability could not be checked. Try again later."),
    ).toBeInTheDocument();

    answer = available;
    fireEvent.click(tryAgain);

    expect(await screen.findByText(/Demo mode is enabled/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Try again" })).not.toBeInTheDocument();
    expect(within(mainNav()).getByRole("link", { name: "Demo mode" })).toBeInTheDocument();
  });
});

const CREATED_ID = "66666666-6666-6666-6666-666666666666";

function isCreate(url: string, init: RequestInit = {}) {
  return url === "/api/investigations" && init.method === "POST";
}

/** Renders the Demo Mode page with `POST /api/investigations` answered by `create`. */
function renderWithLaunch(
  create: () => Response | Promise<Response>,
  extraRoutes: RouteObject[] = [],
) {
  const fetchMock = mockApi(undefined, (url, init) => {
    if (url === "/api/demo/access") {
      return available();
    }
    if (isCreate(url, init)) {
      return create();
    }
    return jsonResponse({}, 404);
  });
  const router = createMemoryRouter([...routes, ...extraRoutes], { initialEntries: ["/demo"] });
  render(<RouterProvider router={router} />);
  return { fetchMock, router };
}

/** Waits until a launch row can be run; the row is replaced once access is granted. */
async function launchRow(name = "Worker recovery") {
  const row = () =>
    within(screen.getByRole("list", { name: "Demonstrations" })).getByRole("listitem", {
      name,
    });
  await waitFor(() =>
    expect(within(row()).getByRole("button", { name: "Run demonstration" })).toBeEnabled(),
  );
  return { row: row(), button: within(row()).getByRole("button", { name: "Run demonstration" }) };
}

/** The prepared `SYN-IMPORT-003` request, pinned here independently of the scenario constants. */
const BLUEHAVEN_REQUEST = {
  customer_reference: "CUST-2010",
  problem_description:
    "Bluehaven Manufacturing has repeated nightly inventory import failures. The customer thinks " +
    "the platform had an outage. Can we confirm a single root cause?",
};

describe("worker recovery launch", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("starts the prepared investigation and opens it with the recovery walkthrough", async () => {
    const { fetchMock, router } = renderWithLaunch(() =>
      jsonResponse({ id: CREATED_ID, customer_reference: "CUST-2010", status: "pending" }, 201),
    );
    const { button } = await launchRow();

    await userEvent.click(button);

    await waitFor(() =>
      expect(router.state.location.pathname).toBe(`/investigations/${CREATED_ID}`),
    );
    expect(router.state.location.search).toBe("?tour=worker-recovery");
    const creates = fetchMock.mock.calls.filter(([url, init]) => isCreate(url, init));
    expect(creates).toHaveLength(1);
    expect(JSON.parse(creates[0][1]?.body as string)).toEqual({
      customer_reference: WORKER_RECOVERY_SCENARIO.customerReference,
      problem_description: WORKER_RECOVERY_SCENARIO.problemDescription,
    });
    expect(JSON.parse(creates[0][1]?.body as string)).toEqual(BLUEHAVEN_REQUEST);
    expect(new Headers(creates[0][1]?.headers).get("X-CSRF-Token")).toBe(ALICE_SESSION.csrf_token);
  });

  it("starts only one investigation while starting", async () => {
    let respond: (response: Response) => void = () => {};
    const { fetchMock } = renderWithLaunch(
      () => new Promise<Response>((resolve) => (respond = resolve)),
    );
    const { row, button } = await launchRow();

    await userEvent.click(button);
    const starting = await within(row).findByRole("button", { name: "Starting demonstration…" });
    expect(starting).toBeDisabled();
    await userEvent.click(starting);

    expect(fetchMock.mock.calls.filter(([url, init]) => isCreate(url, init))).toHaveLength(1);
    await act(async () => respond(jsonResponse({ id: CREATED_ID }, 201)));
  });

  it("explains a failed start in its row and allows another attempt", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const { router } = renderWithLaunch(() => jsonResponse({ detail: "boom" }, 500));
    const { row, button } = await launchRow();

    await userEvent.click(button);

    expect(await within(row).findByRole("alert")).toHaveTextContent(
      "The investigation could not be started. Try again in a moment.",
    );
    expect(within(row).getByRole("button", { name: "Run demonstration" })).toBeEnabled();
    expect(router.state.location.pathname).toBe("/demo");
  });
});

describe("SSE reconnection launch", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("starts the prepared investigation and opens it with the reconnection walkthrough", async () => {
    const { fetchMock, router } = renderWithLaunch(() =>
      jsonResponse({ id: CREATED_ID, customer_reference: "CUST-2010", status: "pending" }, 201),
    );
    const { button } = await launchRow("SSE reconnection");

    await userEvent.click(button);

    await waitFor(() =>
      expect(router.state.location.pathname).toBe(`/investigations/${CREATED_ID}`),
    );
    expect(router.state.location.search).toBe("?tour=sse-replay");
    const creates = fetchMock.mock.calls.filter(([url, init]) => isCreate(url, init));
    expect(creates).toHaveLength(1);
    expect(JSON.parse(creates[0][1]?.body as string)).toEqual({
      customer_reference: SSE_REPLAY_SCENARIO.customerReference,
      problem_description: SSE_REPLAY_SCENARIO.problemDescription,
    });
    expect(JSON.parse(creates[0][1]?.body as string)).toEqual(BLUEHAVEN_REQUEST);
  });

  it("does not open an investigation whose row was replaced while it was starting", async () => {
    let respond: (response: Response) => void = () => {};
    let access = available;
    const fetchMock = mockApi(undefined, (url, init) => {
      if (url === "/api/demo/access") {
        return access();
      }
      if (isCreate(url, init)) {
        return new Promise<Response>((resolve) => (respond = resolve));
      }
      return jsonResponse({}, 404);
    });
    const router = createMemoryRouter(routes, { initialEntries: ["/demo"] });
    render(<RouterProvider router={router} />);
    const worker = await launchRow("Worker recovery");
    await userEvent.click(worker.button);
    await within(worker.row).findByRole("button", { name: "Starting demonstration…" });

    // The role is revoked; starting another demonstration finds out and checks access again,
    // which replaces every row while the page stays shown.
    access = () => jsonResponse({ detail: "Demo Mode requires a demo operator." }, 403);
    await userEvent.click((await launchRow("SSE reconnection")).button);
    expect(
      await screen.findByText("Your account is not authorized to run demonstrations."),
    ).toBeInTheDocument();
    await act(async () => respond(jsonResponse({ id: CREATED_ID }, 201)));

    expect(router.state.location.pathname).toBe("/demo");
    expect(fetchMock.mock.calls.filter(([url, init]) => isCreate(url, init))).toHaveLength(1);
  });

  it("submits nothing when its row is replaced while its access check is pending", async () => {
    // Access checks in order: the page's, then each start's, then the page's again.
    let releaseHeld: (response: Response) => void = () => {};
    const revoked = () => jsonResponse({ detail: "Demo Mode requires a demo operator." }, 403);
    const checks: (() => Response | Promise<Response>)[] = [
      available,
      () => new Promise<Response>((resolve) => (releaseHeld = resolve)),
      revoked,
      revoked,
    ];
    const fetchMock = mockApi(undefined, (url, init) => {
      if (url === "/api/demo/access") {
        return (checks.shift() ?? revoked)();
      }
      if (isCreate(url, init)) {
        return jsonResponse({ id: CREATED_ID }, 201);
      }
      return jsonResponse({}, 404);
    });
    const router = createMemoryRouter(routes, { initialEntries: ["/demo"] });
    render(<RouterProvider router={router} />);
    const worker = await launchRow("Worker recovery");
    await userEvent.click(worker.button);
    await within(worker.row).findByRole("button", { name: "Starting demonstration…" });

    // Starting another demonstration finds access revoked and checks it again, which replaces
    // every row, including the one still waiting for its own access check.
    await userEvent.click((await launchRow("SSE reconnection")).button);
    expect(
      await screen.findByText("Your account is not authorized to run demonstrations."),
    ).toBeInTheDocument();
    await act(async () => releaseHeld(available()));

    expect(fetchMock.mock.calls.filter(([url, init]) => isCreate(url, init))).toHaveLength(0);
    expect(router.state.location.pathname).toBe("/demo");
  });

  // A router runs only its last registered blocker, so every row shares one page observer.
  it.each(["Worker recovery", "SSE reconnection"])(
    "does not open a %s investigation started before a pending navigation away",
    async (name) => {
      let respond: (response: Response) => void = () => {};
      let arrive = () => {};
      // The destination's loader keeps the navigation pending while this page is still shown.
      const slow: RouteObject = {
        path: "/slow",
        loader: () => new Promise<null>((resolve) => (arrive = () => resolve(null))),
        element: <p>Slow destination</p>,
      };
      const { router } = renderWithLaunch(
        () => new Promise<Response>((resolve) => (respond = resolve)),
        [slow],
      );
      const { row, button } = await launchRow(name);
      await userEvent.click(button);
      await within(row).findByRole("button", { name: "Starting demonstration…" });

      let navigation: Promise<void> = Promise.resolve();
      act(() => {
        navigation = router.navigate("/slow");
      });
      await act(async () => respond(jsonResponse({ id: CREATED_ID }, 201)));
      await act(async () => {
        arrive();
        await navigation;
      });

      expect(router.state.location.pathname).toBe("/slow");
      expect(await screen.findByText("Slow destination")).toBeInTheDocument();
    },
  );
});
