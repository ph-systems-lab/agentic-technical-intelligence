import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { lazy } from "react";
import { createMemoryRouter, RouterProvider, type RouteObject } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AI_INVESTIGATION_SCENARIO } from "../demo/scenarios";
import { routes } from "../routes";
import { ALICE_SESSION, jsonResponse, mockApi } from "../test/session";

const CREATED_ID = "44444444-4444-4444-4444-444444444444";

/** The prepared `SYN-IMPORT-003` request, pinned here independently of the scenario constants. */
const BLUEHAVEN_REQUEST = {
  customer_reference: "CUST-2010",
  problem_description:
    "Bluehaven Manufacturing has repeated nightly inventory import failures. The customer thinks " +
    "the platform had an outage. Can we confirm a single root cause?",
};

type Answer = () => Response | Promise<Response>;

const available: Answer = () => jsonResponse({ status: "available" });
const forbidden: Answer = () =>
  jsonResponse({ detail: "Demo Mode requires a demo operator." }, 403);

function created(): Response {
  return jsonResponse(
    { id: CREATED_ID, customer_reference: AI_INVESTIGATION_SCENARIO.customerReference },
    201,
  );
}

function isCreate(url: string, init: RequestInit = {}) {
  return url === "/api/investigations" && init.method === "POST";
}

/**
 * Renders the demonstration page. `demoAccess` answers every `GET /api/demo/access` in turn, the
 * last answer repeating; `create` answers `POST /api/investigations`. `extraRoutes` are added to
 * the application's routes.
 */
function renderPage(
  demoAccess: Answer[],
  create: Answer = created,
  extraRoutes: RouteObject[] = [],
) {
  const answers = [...demoAccess];
  const fetchMock = mockApi(undefined, (url, init) => {
    if (url === "/api/demo/access") {
      return (answers.length > 1 ? answers.shift()! : answers[0])();
    }
    if (isCreate(url, init)) {
      return create();
    }
    if (url === `/api/investigations/${CREATED_ID}`) {
      return jsonResponse({
        id: CREATED_ID,
        customer_reference: AI_INVESTIGATION_SCENARIO.customerReference,
        problem_description: AI_INVESTIGATION_SCENARIO.problemDescription,
        status: "pending",
        diagnosis: null,
        created_at: "2026-11-25T10:00:00Z",
        updated_at: "2026-11-25T10:00:00Z",
      });
    }
    return jsonResponse({}, 404);
  });
  const router = createMemoryRouter([...routes, ...extraRoutes], {
    initialEntries: ["/demo/ai-investigation"],
  });
  render(<RouterProvider router={router} />);
  return { fetchMock, router };
}

function createRequests(fetchMock: ReturnType<typeof mockApi>) {
  return fetchMock.mock.calls.filter(([url, init]) => isCreate(url, init));
}

function accessChecks(fetchMock: ReturnType<typeof mockApi>) {
  return fetchMock.mock.calls.filter(([url]) => url === "/api/demo/access");
}

/** Waits until the investigation list has replaced the demonstration page. */
async function leftForInvestigations() {
  await screen.findByRole("heading", { level: 1, name: "Investigations" });
}

/**
 * A destination whose loader waits until `arrive` is called, so navigating there stays pending
 * while the demonstration page is still shown.
 */
function slowDestination() {
  let arrive = () => {};
  const route: RouteObject = {
    path: "/slow",
    loader: () => new Promise<null>((resolve) => (arrive = () => resolve(null))),
    element: <p>Slow destination</p>,
  };
  return { route, arrive: () => arrive() };
}

/**
 * A destination page that renders only once `arrive` is called. The router has already moved
 * there, but React keeps showing the demonstration page until then.
 */
function slowRender() {
  let arrive = () => {};
  const SlowPage = lazy(
    () =>
      new Promise<{ default: () => React.JSX.Element }>(
        (resolve) => (arrive = () => resolve({ default: () => <p>Slow page</p> })),
      ),
  );
  const route: RouteObject = { path: "/slow-render", element: <SlowPage /> };
  return { route, arrive: () => arrive() };
}

/** A response read entirely in microtasks, so a test can settle it at a chosen moment. */
function immediateResponse(body: unknown, status: number): Response {
  return { ok: status < 300, status, json: async () => body } as Response;
}

/**
 * Waits until React has run the effects of the page just shown. A lazily loaded page renders
 * outside act, and React runs its effects in a later task, after the page is already in the DOM.
 */
async function pageSetUp() {
  await act(() => new Promise<void>((resolve) => setTimeout(resolve, 0)));
}

async function startButton() {
  return screen.findByRole("button", { name: "Start investigation" });
}

describe("AI investigation demonstration", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("introduces the prepared scenario to a demo operator", async () => {
    renderPage([available]);

    expect(
      await screen.findByRole("heading", { level: 1, name: "AI investigation" }),
    ).toBeInTheDocument();
    expect(await screen.findByRole("region", { name: "Scenario" })).toHaveTextContent(
      `${AI_INVESTIGATION_SCENARIO.customerName} (${AI_INVESTIGATION_SCENARIO.customerReference})`,
    );
    expect(screen.getByText(AI_INVESTIGATION_SCENARIO.problemDescription)).toBeInTheDocument();
    expect(await startButton()).toBeEnabled();
    expect(screen.getByRole("link", { name: "Back to Demo mode" })).toHaveAttribute(
      "href",
      "/demo",
    );
  });

  it("holds only the customer and reported problem, never an expected result", () => {
    expect(Object.keys(AI_INVESTIGATION_SCENARIO).sort()).toEqual([
      "customerName",
      "customerReference",
      "problemDescription",
    ]);
  });

  it.each([
    ["an ordinary engineer", forbidden, "Your account is not authorized to run demonstrations."],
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
  ])("shows neither the scenario nor the launch to %s", async (_case, demoAccess, notice) => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const { fetchMock } = renderPage([demoAccess]);

    expect(await screen.findByText(notice)).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Scenario" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Start investigation" })).not.toBeInTheDocument();
    expect(createRequests(fetchMock)).toHaveLength(0);
  });

  it("shows a checking state until the API answers", async () => {
    renderPage([() => new Promise<Response>(() => {})]);

    expect(
      await screen.findByText("Checking whether demonstrations are available…"),
    ).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Start investigation" })).not.toBeInTheDocument();
  });

  it("starts a real investigation of the scenario and opens it with the tour", async () => {
    const { fetchMock, router } = renderPage([available]);

    await userEvent.click(await startButton());

    await waitFor(() =>
      expect(router.state.location.pathname).toBe(`/investigations/${CREATED_ID}`),
    );
    expect(router.state.location.search).toBe("?tour=ai-investigation");
    // Checked on opening the page, before starting, and again for the investigation's tour.
    await waitFor(() => expect(accessChecks(fetchMock)).toHaveLength(3));
    const [[, init]] = createRequests(fetchMock);
    expect(JSON.parse(init?.body as string)).toEqual({
      customer_reference: AI_INVESTIGATION_SCENARIO.customerReference,
      problem_description: AI_INVESTIGATION_SCENARIO.problemDescription,
    });
    expect(JSON.parse(init?.body as string)).toEqual(BLUEHAVEN_REQUEST);
    expect(new Headers(init?.headers).get("X-CSRF-Token")).toBe(ALICE_SESSION.csrf_token);
  });

  it("starts only one investigation while starting", async () => {
    let respond: (response: Response) => void = () => {};
    const { fetchMock } = renderPage(
      [available],
      () => new Promise<Response>((resolve) => (respond = resolve)),
    );
    const button = await startButton();

    await userEvent.click(button);
    await waitFor(() => expect(createRequests(fetchMock)).toHaveLength(1));
    const starting = screen.getByRole("button", { name: "Starting investigation…" });
    expect(starting).toBeDisabled();
    await userEvent.click(starting);

    expect(createRequests(fetchMock)).toHaveLength(1);
    respond(created());
  });

  it("does not start when demo access was revoked since the page opened", async () => {
    const { fetchMock } = renderPage([available, forbidden]);

    await userEvent.click(await startButton());

    expect(
      await screen.findByText("Your account is not authorized to run demonstrations."),
    ).toBeInTheDocument();
    expect(createRequests(fetchMock)).toHaveLength(0);
    expect(screen.queryByRole("region", { name: "Scenario" })).not.toBeInTheDocument();
  });

  it.each([
    [
      "denied",
      () => jsonResponse({ detail: "Customer access denied." }, 403),
      "The API denied starting the investigation. Your account may not have access to the demo customer, or your session may have changed. Reload the page and try again.",
    ],
    [
      "failing",
      () => jsonResponse({ detail: "boom" }, 500),
      "The investigation could not be started. Try again in a moment.",
    ],
    [
      "unreachable",
      () => Promise.reject(new TypeError("Failed to fetch")),
      "The investigation could not be started. Check your connection and try again.",
    ],
  ])("explains a %s start and allows another attempt", async (_case, create, message) => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const { router } = renderPage([available], create);

    await userEvent.click(await startButton());

    expect(await screen.findByRole("alert")).toHaveTextContent(message);
    expect(await startButton()).toBeEnabled();
    expect(router.state.location.pathname).toBe("/demo/ai-investigation");
  });

  it("explains a failed access check when starting", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const { fetchMock } = renderPage([available, () => jsonResponse({ detail: "boom" }, 503)]);

    await userEvent.click(await startButton());

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "The investigation could not be started. Try again in a moment.",
    );
    expect(createRequests(fetchMock)).toHaveLength(0);
  });

  it("does not start after the engineer left while access was being checked", async () => {
    let allow: (response: Response) => void = () => {};
    const { fetchMock, router } = renderPage([
      available,
      () => new Promise<Response>((resolve) => (allow = resolve)),
    ]);
    await userEvent.click(await startButton());
    await waitFor(() => expect(accessChecks(fetchMock)).toHaveLength(2));

    await act(() => router.navigate("/investigations"));
    await leftForInvestigations();
    await act(async () => allow(jsonResponse({ status: "available" })));
    await act(async () => {});

    expect(createRequests(fetchMock)).toHaveLength(0);
    expect(router.state.location.pathname).toBe("/investigations");
  });

  it("does not navigate after the engineer left, nor cancel the started investigation", async () => {
    let respond: (response: Response) => void = () => {};
    const { fetchMock, router } = renderPage(
      [available],
      () => new Promise<Response>((resolve) => (respond = resolve)),
    );
    await userEvent.click(await startButton());
    await waitFor(() => expect(createRequests(fetchMock)).toHaveLength(1));

    await act(() => router.navigate("/investigations"));
    await leftForInvestigations();
    const [[, init]] = createRequests(fetchMock);
    expect(init?.signal?.aborted ?? false).toBe(false);
    await act(async () => respond(created()));
    await act(async () => {});

    expect(router.state.location.pathname).toBe("/investigations");
    expect(createRequests(fetchMock)).toHaveLength(1);
  });

  it("does not start a second investigation after returning while one is starting", async () => {
    let respond: (response: Response) => void = () => {};
    const { fetchMock, router } = renderPage(
      [available],
      () => new Promise<Response>((resolve) => (respond = resolve)),
    );
    await userEvent.click(await startButton());
    await waitFor(() => expect(createRequests(fetchMock)).toHaveLength(1));
    await act(() => router.navigate("/investigations"));
    await leftForInvestigations();

    await act(() => router.navigate("/demo/ai-investigation"));

    const starting = await screen.findByRole("button", { name: "Starting investigation…" });
    expect(starting).toBeDisabled();
    await userEvent.click(starting);
    expect(createRequests(fetchMock)).toHaveLength(1);
    await act(async () => respond(created()));
    await waitFor(() =>
      expect(router.state.location.pathname).toBe(`/investigations/${CREATED_ID}`),
    );
    expect(createRequests(fetchMock)).toHaveLength(1);
  });

  it("does not start once navigation away began while access was being checked", async () => {
    let allow: (response: Response) => void = () => {};
    const slow = slowDestination();
    const { fetchMock, router } = renderPage(
      [available, () => new Promise<Response>((resolve) => (allow = resolve))],
      created,
      [slow.route],
    );
    await userEvent.click(await startButton());
    await waitFor(() => expect(accessChecks(fetchMock)).toHaveLength(2));

    let navigation: Promise<void> = Promise.resolve();
    act(() => {
      navigation = router.navigate("/slow");
    });
    // The demonstration page is still shown while the destination loads.
    expect(screen.getByRole("heading", { level: 1, name: "AI investigation" })).toBeInTheDocument();
    await act(async () => allow(jsonResponse({ status: "available" })));
    await act(async () => {});

    expect(createRequests(fetchMock)).toHaveLength(0);
    await act(async () => {
      slow.arrive();
      await navigation;
    });
    expect(router.state.location.pathname).toBe("/slow");
    expect(screen.getByText("Slow destination")).toBeInTheDocument();
  });

  it("respects a destination chosen while the investigation was being created", async () => {
    let respond: (response: Response) => void = () => {};
    const slow = slowDestination();
    const { fetchMock, router } = renderPage(
      [available],
      () => new Promise<Response>((resolve) => (respond = resolve)),
      [slow.route],
    );
    await userEvent.click(await startButton());
    await waitFor(() => expect(createRequests(fetchMock)).toHaveLength(1));

    let navigation: Promise<void> = Promise.resolve();
    act(() => {
      navigation = router.navigate("/slow");
    });
    await act(async () => respond(created()));
    await act(async () => {});
    await act(async () => {
      slow.arrive();
      await navigation;
    });

    expect(router.state.location.pathname).toBe("/slow");
    expect(createRequests(fetchMock)).toHaveLength(1);
    const [[, init]] = createRequests(fetchMock);
    expect(init?.signal?.aborted ?? false).toBe(false);
  });

  it.each([
    ["created", immediateResponse({ id: CREATED_ID }, 201)],
    ["rejected", immediateResponse({ detail: "boom" }, 500)],
  ])(
    "does not stay disabled when a launch is %s between returning and subscribing",
    async (outcome, response) => {
      vi.spyOn(console, "error").mockImplementation(() => {});
      let respond: (response: Response) => void = () => {};
      const { fetchMock, router } = renderPage(
        [available],
        () => new Promise<Response>((resolve) => (respond = resolve)),
      );
      await userEvent.click(await startButton());
      await waitFor(() => expect(createRequests(fetchMock)).toHaveLength(1));
      await act(() => router.navigate("/investigations"));
      await leftForInvestigations();

      // Outside act, React runs the returning page's effects in a task after rendering it. A
      // mutation observer settles the launch in between, as soon as the page is in the DOM.
      const environment = globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean };
      const actEnvironment = environment.IS_REACT_ACT_ENVIRONMENT;
      environment.IS_REACT_ACT_ENVIRONMENT = false;
      const observer = new MutationObserver(() => {
        if (screen.queryByRole("heading", { level: 1, name: "AI investigation" })) {
          observer.disconnect();
          respond(response);
        }
      });
      try {
        observer.observe(document.body, { childList: true, subtree: true });
        void router.navigate("/demo/ai-investigation");
        if (outcome === "created") {
          await waitFor(() =>
            expect(router.state.location.pathname).toBe(`/investigations/${CREATED_ID}`),
          );
        } else {
          expect(await startButton()).toBeEnabled();
          expect(screen.getByRole("alert")).toHaveTextContent(
            "The investigation could not be started. Try again in a moment.",
          );
        }
      } finally {
        observer.disconnect();
        environment.IS_REACT_ACT_ENVIRONMENT = actEnvironment;
      }
      expect(createRequests(fetchMock)).toHaveLength(1);
    },
  );

  it("is usable again after going Back before the destination rendered", async () => {
    let allow: (response: Response) => void = () => {};
    const slow = slowRender();
    const { fetchMock, router } = renderPage(
      [available, () => new Promise<Response>((resolve) => (allow = resolve)), available],
      created,
      [slow.route],
    );
    await userEvent.click(await startButton());
    await waitFor(() => expect(accessChecks(fetchMock)).toHaveLength(2));

    await act(async () => {
      void router.navigate("/slow-render");
    });
    expect(router.state.location.pathname).toBe("/slow-render");
    expect(screen.getByRole("heading", { level: 1, name: "AI investigation" })).toBeInTheDocument();
    await act(() => router.navigate(-1));
    expect(router.state.location.pathname).toBe("/demo/ai-investigation");

    // The check started before leaving is abandoned: it submits nothing and leaves Start usable.
    await act(async () => allow(jsonResponse({ status: "available" })));
    expect(createRequests(fetchMock)).toHaveLength(0);
    const start = await startButton();
    expect(start).toBeEnabled();

    await userEvent.click(start);
    await waitFor(() =>
      expect(router.state.location.pathname).toBe(`/investigations/${CREATED_ID}`),
    );
    expect(createRequests(fetchMock)).toHaveLength(1);
    expect(screen.queryByText("Slow page")).not.toBeInTheDocument();
  });

  it("does not start when Start is clicked while navigation away is pending", async () => {
    const slow = slowDestination();
    const { fetchMock, router } = renderPage([available], created, [slow.route]);
    const start = await startButton();
    // A navigation that begins before the page is set up is an accepted limitation.
    await pageSetUp();

    let navigation: Promise<void> = Promise.resolve();
    act(() => {
      navigation = router.navigate("/slow");
    });
    // The demonstration page is still shown while the destination loads.
    expect(screen.getByRole("heading", { level: 1, name: "AI investigation" })).toBeInTheDocument();
    await userEvent.click(start);
    await act(async () => {});

    expect(createRequests(fetchMock)).toHaveLength(0);
    await act(async () => {
      slow.arrive();
      await navigation;
    });
    expect(router.state.location.pathname).toBe("/slow");
    expect(createRequests(fetchMock)).toHaveLength(0);
  });
});
