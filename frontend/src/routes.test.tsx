import { act, render, screen, within } from "@testing-library/react";
import { lazy, type JSX } from "react";
import { createMemoryRouter, RouterProvider, type RouteObject } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppShell } from "./components/layout/AppShell";
import { RouteError } from "./components/RouteError";
import { useDemoAccess } from "./demo/access";
import { routes } from "./routes";
import { SessionProvider } from "./session/SessionProvider";
import { jsonResponse, mockApi } from "./test/session";

const DETAIL_ID = "44444444-4444-4444-4444-444444444444";

function renderAt(path: string, routeConfig: RouteObject[] = routes) {
  const router = createMemoryRouter(routeConfig, { initialEntries: [path] });
  render(<RouterProvider router={router} />);
  return router;
}

function mainNav() {
  // The sidebar and the mobile header both render the main navigation; jsdom applies no CSS.
  return screen.getAllByRole("navigation", { name: "Main" })[0];
}

function SignedInShell() {
  return (
    <SessionProvider>
      <AppShell />
    </SessionProvider>
  );
}

describe("application routes", () => {
  beforeEach(() => {
    mockApi();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("redirects the root path to the investigation list", async () => {
    const router = renderAt("/");

    expect(await screen.findByRole("heading", { name: "Investigations" })).toBeInTheDocument();
    expect(router.state.location.pathname).toBe("/investigations");
    expect(within(mainNav()).getByRole("link", { name: "Investigations" })).toHaveAttribute(
      "aria-current",
      "page",
    );
  });

  it("renders the new investigation page and marks it active", async () => {
    renderAt("/investigations/new");

    expect(await screen.findByRole("heading", { name: "New investigation" })).toBeInTheDocument();
    expect(within(mainNav()).getByRole("link", { name: "New investigation" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(within(mainNav()).getByRole("link", { name: "Investigations" })).not.toHaveAttribute(
      "aria-current",
    );
  });

  it("shows demo mode after new investigation in the navigation and marks it active", async () => {
    mockApi(undefined, (url) =>
      url === "/api/demo/access" ? jsonResponse({ status: "available" }) : jsonResponse({}, 404),
    );
    renderAt("/demo");

    expect(await screen.findByRole("heading", { name: "Demo mode" })).toBeInTheDocument();
    await within(mainNav()).findByRole("link", { name: "Demo mode" });
    const links = within(mainNav()).getAllByRole("link");
    expect(links.map((link) => link.textContent)).toEqual([
      "Investigations",
      "New investigation",
      "Demo mode",
    ]);
    expect(links[2]).toHaveAttribute("href", "/demo");
    // The Demo mode icon is slightly heavier than the default stroke of the other icons.
    const strokes = links.map((link) => link.querySelector("svg")?.getAttribute("stroke-width"));
    expect(strokes).toEqual(["2", "2", "2.5"]);
    // Only the Demo mode icon uses the accent color; the others follow the item's text color.
    const accented = links.map((link) =>
      link.querySelector("svg")?.classList.contains("text-accent"),
    );
    expect(accented).toEqual([false, false, true]);
    expect(links[2]).toHaveAttribute("aria-current", "page");
    expect(links[0]).not.toHaveAttribute("aria-current");
  });

  it("shows the engineer's name and role, a separate log out row, and a divider before demo mode", async () => {
    mockApi(undefined, (url) =>
      url === "/api/demo/access" ? jsonResponse({ status: "available" }) : jsonResponse([]),
    );
    renderAt("/investigations");

    const sidebar = await screen.findByRole("complementary");
    expect(await within(sidebar).findByText("Alice Moreau")).toBeInTheDocument();
    expect(within(sidebar).getByText("Alice Moreau").nextElementSibling).toHaveTextContent(
      /^Engineer$/,
    );
    expect(within(sidebar).queryByText("alice.moreau@example.com")).not.toBeInTheDocument();
    expect(within(sidebar).getByRole("button", { name: "Log out" })).toHaveTextContent("Log out");

    const nav = within(sidebar).getByRole("navigation", { name: "Main" });
    const demo = await within(nav).findByRole("link", { name: "Demo mode" });
    const divider = demo.previousElementSibling;
    expect(divider).toHaveAttribute("aria-hidden", "true");
    expect(divider).toHaveClass("border-t");
  });

  it.each([
    { access: "forbidden", status: 403 },
    { access: "disabled", status: 404 },
  ])("hides demo mode and its divider once demo access is $access", async ({ access, status }) => {
    mockApi(undefined, (url) =>
      url === "/api/demo/access" ? jsonResponse({ detail: "No" }, status) : jsonResponse([]),
    );
    // Reports the shell's resolved access, which the sidebar does not show while it is hidden.
    function AccessProbe() {
      return <p>Demo access: {useDemoAccess().access}</p>;
    }
    renderAt("/", [
      {
        path: "/",
        element: <SignedInShell />,
        children: [{ index: true, element: <AccessProbe /> }],
      },
    ]);

    expect(await screen.findByText(`Demo access: ${access}`)).toBeInTheDocument();
    const sidebar = screen.getByRole("complementary");
    const nav = within(sidebar).getByRole("navigation", { name: "Main" });
    expect(nav.querySelector('[aria-hidden="true"].border-t')).toBeNull();
    expect(
      within(nav)
        .getAllByRole("link")
        .map((link) => link.textContent),
    ).toEqual(["Investigations", "New investigation"]);
  });

  it("renders the investigation detail layout with the activity panel", async () => {
    mockApi(undefined, (url) =>
      url === `/api/investigations/${DETAIL_ID}`
        ? jsonResponse({
            id: DETAIL_ID,
            customer_reference: "CUST-1001",
            problem_description: "API authentication failures",
            status: "running",
            diagnosis: null,
            created_at: "2026-11-13T10:39:00Z",
            updated_at: "2026-11-13T10:40:00Z",
          })
        : jsonResponse({}, 404),
    );

    renderAt(`/investigations/${DETAIL_ID}`);

    expect(
      await screen.findByRole("heading", { level: 1, name: "API authentication failures" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("complementary", { name: "Activity" })).toBeInTheDocument();
    expect(within(mainNav()).getByRole("link", { name: "Investigations" })).toHaveAttribute(
      "aria-current",
      "page",
    );
  });

  it("shows a not-found page inside the shell for unknown paths", async () => {
    renderAt("/does-not-exist");

    expect(await screen.findByRole("heading", { name: "Page not found" })).toBeInTheDocument();
    expect(mainNav()).toBeInTheDocument();
  });

  it("keeps the shell visible when a page fails to render", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    function BrokenPage(): never {
      throw new Error("boom");
    }
    const brokenRoutes: RouteObject[] = [
      {
        path: "/",
        element: <SignedInShell />,
        errorElement: <RouteError />,
        children: [
          { errorElement: <RouteError />, children: [{ index: true, element: <BrokenPage /> }] },
        ],
      },
    ];

    renderAt("/", brokenRoutes);

    expect(await screen.findByRole("alert")).toHaveTextContent("Something went wrong");
    expect(screen.queryByText("boom")).not.toBeInTheDocument();
    expect(mainNav()).toBeInTheDocument();
  });

  it("shows the loading state while a page loads", async () => {
    let resolvePage: (module: { default: () => JSX.Element }) => void = () => {};
    const SlowPage = lazy(
      () =>
        new Promise<{ default: () => JSX.Element }>((resolve) => {
          resolvePage = resolve;
        }),
    );
    const slowRoutes: RouteObject[] = [
      {
        path: "/",
        element: <SignedInShell />,
        children: [{ index: true, element: <SlowPage /> }],
      },
    ];

    renderAt("/", slowRoutes);

    expect(await screen.findByRole("status")).toHaveTextContent("Loading…");
    expect(mainNav()).toBeInTheDocument();

    await act(async () => resolvePage({ default: () => <h1>Loaded page</h1> }));

    expect(await screen.findByRole("heading", { name: "Loaded page" })).toBeInTheDocument();
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
  });
});
