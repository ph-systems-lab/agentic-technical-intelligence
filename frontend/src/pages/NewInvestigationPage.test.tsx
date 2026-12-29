import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { CustomerDirectoryEntry } from "../customers/customers";
import { routes } from "../routes";
import { ALICE_SESSION, jsonResponse, mockApi } from "../test/session";

const ACME: CustomerDirectoryEntry = {
  customer_id: "c0000000-0000-0000-0000-000000001001",
  reference: "CUST-1001",
  name: "Acme Analytics",
};

const GLOBEX: CustomerDirectoryEntry = {
  customer_id: "c0000000-0000-0000-0000-000000001002",
  reference: "CUST-1002",
  name: "Globex Logistics",
};

const CREATED_ID = "33333333-3333-3333-3333-333333333333";

type Handler = (url: string, init: RequestInit) => Response | Promise<Response>;

function isCustomerSearch(url: string) {
  return url.startsWith("/api/customers?");
}

function isCreate(url: string, init: RequestInit) {
  return url === "/api/investigations" && init.method === "POST";
}

/** Answers customer searches by filtering `customers` and creations with `create`. */
function api(customers: CustomerDirectoryEntry[], create: Handler = createdResponse): Handler {
  return (url, init) => {
    if (isCustomerSearch(url)) {
      const query = new URL(url, "http://localhost").searchParams.get("q")?.toLowerCase() ?? "";
      return jsonResponse(
        customers.filter(
          ({ name, reference }) =>
            name.toLowerCase().includes(query) || reference.toLowerCase().includes(query),
        ),
      );
    }
    if (isCreate(url, init)) {
      return create(url, init);
    }
    if (url === `/api/investigations/${CREATED_ID}`) {
      return jsonResponse(createdInvestigation());
    }
    return jsonResponse({}, 404);
  };
}

function createdResponse(): Response {
  return jsonResponse(
    { id: CREATED_ID, customer_reference: ACME.reference, status: "pending" },
    201,
  );
}

function createdInvestigation() {
  return {
    id: CREATED_ID,
    customer_reference: ACME.reference,
    problem_description: "HTTP 401 errors since the key rotation",
    status: "pending",
    diagnosis: null,
    created_at: "2026-11-13T10:39:00Z",
    updated_at: "2026-11-13T10:39:00Z",
  };
}

function createRequests(fetchMock: ReturnType<typeof mockApi>) {
  return fetchMock.mock.calls.filter(([url, init]) => isCreate(url, init ?? {}));
}

function renderPage() {
  const router = createMemoryRouter(routes, { initialEntries: ["/investigations/new"] });
  render(<RouterProvider router={router} />);
  return router;
}

async function customerOptions() {
  return within(await screen.findByRole("list", { name: "Customers" }));
}

function descriptionField() {
  return screen.getByRole("textbox", { name: "Problem description" });
}

function startButton() {
  return screen.getByRole("button", { name: "Start investigation" });
}

describe("new investigation form", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("lists the accessible customers and narrows them by search", async () => {
    const fetchMock = mockApi(undefined, api([ACME, GLOBEX]));
    renderPage();

    expect(await screen.findByText("Loading customers…")).toBeInTheDocument();
    expect((await customerOptions()).getAllByRole("radio")).toHaveLength(2);

    await userEvent.type(screen.getByRole("searchbox", { name: "Search customers" }), "globex");

    await waitFor(async () =>
      expect((await customerOptions()).getAllByRole("radio")).toHaveLength(1),
    );
    expect(
      (await customerOptions()).getByRole("radio", { name: /Globex Logistics/ }),
    ).toBeVisible();
    const searches = fetchMock.mock.calls.map(([url]) => url).filter(isCustomerSearch);
    expect(searches[0]).toBe("/api/customers?limit=20");
    expect(searches.at(-1)).toBe("/api/customers?limit=20&q=globex");
  });

  it("explains when no customers match the search", async () => {
    mockApi(undefined, api([ACME]));
    renderPage();
    await customerOptions();

    await userEvent.type(screen.getByRole("searchbox", { name: "Search customers" }), "nobody");

    expect(
      await screen.findByText("No accessible customers match your search."),
    ).toBeInTheDocument();
  });

  it("shows a customer search error and searches again on retry", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    let failing = true;
    mockApi(undefined, (url, init) =>
      failing && isCustomerSearch(url)
        ? jsonResponse({ detail: "Unavailable" }, 503)
        : api([ACME])(url, init),
    );
    renderPage();

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Customers could not be loaded.");
    failing = false;
    await userEvent.click(within(alert).getByRole("button", { name: "Try again" }));

    expect((await customerOptions()).getByRole("radio", { name: /Acme Analytics/ })).toBeVisible();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("requires a customer and a problem description before submitting", async () => {
    const fetchMock = mockApi(undefined, api([ACME]));
    renderPage();
    await customerOptions();

    await userEvent.type(descriptionField(), "   ");
    await userEvent.click(startButton());

    expect(screen.getByText("Select a customer.")).toBeInTheDocument();
    expect(screen.getByText("Describe the problem.")).toBeInTheDocument();
    expect(descriptionField()).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByRole("searchbox", { name: "Search customers" })).toHaveFocus();
    expect(createRequests(fetchMock)).toHaveLength(0);

    await userEvent.click((await customerOptions()).getByRole("radio", { name: /Acme/ }));
    expect(screen.queryByText("Select a customer.")).not.toBeInTheDocument();
    await userEvent.click(startButton());
    expect(descriptionField()).toHaveFocus();
    expect(createRequests(fetchMock)).toHaveLength(0);
  });

  it("creates the investigation and opens its detail page", async () => {
    let respond: (response: Response) => void = () => {};
    const fetchMock = mockApi(
      undefined,
      api([ACME, GLOBEX], () => new Promise<Response>((resolve) => (respond = resolve))),
    );
    const router = renderPage();

    await userEvent.click((await customerOptions()).getByRole("radio", { name: /Acme/ }));
    expect(screen.getByText("Selected: Acme Analytics (CUST-1001)")).toBeInTheDocument();
    await userEvent.type(descriptionField(), "  HTTP 401 errors since the key rotation  ");
    await userEvent.click(startButton());

    const pending = screen.getByRole("button", { name: "Starting investigation…" });
    expect(pending).toBeDisabled();
    const [[, init]] = createRequests(fetchMock);
    expect(JSON.parse(String(init?.body))).toEqual({
      customer_reference: "CUST-1001",
      problem_description: "HTTP 401 errors since the key rotation",
    });
    expect(new Headers(init?.headers).get("X-CSRF-Token")).toBe(ALICE_SESSION.csrf_token);

    respond(createdResponse());
    await waitFor(() =>
      expect(router.state.location.pathname).toBe(`/investigations/${CREATED_ID}`),
    );
    expect(await screen.findByRole("region", { name: "Investigation queued" })).toBeInTheDocument();
  });

  it("explains a rejected customer and asks for another selection", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const fetchMock = mockApi(
      undefined,
      api([ACME], () => jsonResponse({ detail: "Customer access denied." }, 403)),
    );
    const router = renderPage();

    await userEvent.click((await customerOptions()).getByRole("radio", { name: /Acme/ }));
    await userEvent.type(descriptionField(), "Import job failing");
    await userEvent.click(startButton());

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "You no longer have access to this customer. Select another customer.",
    );
    expect(screen.getByText("No customer selected.")).toBeInTheDocument();
    expect(descriptionField()).toHaveValue("Import job failing");
    expect(startButton()).toBeEnabled();
    expect(router.state.location.pathname).toBe("/investigations/new");
    // The customers are listed again so the list reflects the engineer's current access.
    await waitFor(() =>
      expect(fetchMock.mock.calls.filter(([url]) => isCustomerSearch(url))).toHaveLength(2),
    );
  });

  it("keeps the form when submission fails so the engineer can try again", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    let failing = true;
    const fetchMock = mockApi(
      undefined,
      api([ACME], () =>
        failing ? jsonResponse({ detail: "Unavailable" }, 503) : createdResponse(),
      ),
    );
    const router = renderPage();

    await userEvent.click((await customerOptions()).getByRole("radio", { name: /Acme/ }));
    await userEvent.type(descriptionField(), "Import job failing");
    await userEvent.click(startButton());

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "The investigation could not be started. Try again in a moment.",
    );
    failing = false;
    await userEvent.click(startButton());

    await waitFor(() =>
      expect(router.state.location.pathname).toBe(`/investigations/${CREATED_ID}`),
    );
    expect(createRequests(fetchMock)).toHaveLength(2);
  });

  it("returns to the login page when the session ends during submission", async () => {
    mockApi(
      undefined,
      api([ACME], () => jsonResponse({ detail: "Not authenticated." }, 401)),
    );
    const router = renderPage();

    await userEvent.click((await customerOptions()).getByRole("radio", { name: /Acme/ }));
    await userEvent.type(descriptionField(), "Import job failing");
    await userEvent.click(startButton());

    expect(await screen.findByRole("link", { name: "Sign in" })).toBeInTheDocument();
    expect(router.state.location.pathname).toBe("/login");
  });

  it("returns to the investigation list on cancel", async () => {
    mockApi(undefined, api([ACME]));
    const router = renderPage();

    await userEvent.click(await screen.findByRole("link", { name: "Cancel" }));

    expect(router.state.location.pathname).toBe("/investigations");
  });
});
