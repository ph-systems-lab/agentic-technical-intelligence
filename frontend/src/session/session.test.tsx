import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { apiRequest } from "../lib/api";
import { navigateTo } from "../lib/navigation";
import { routes } from "../routes";
import { ALICE_SESSION, jsonResponse, mockApi } from "../test/session";

vi.mock("../lib/navigation", () => ({ navigateTo: vi.fn() }));

const PROVIDER_LOGOUT_URL =
  "http://localhost:8080/realms/ati-demo/protocol/openid-connect/logout?client_id=ati-api";

function logoutResponse(providerLogoutUrl: string | null = null) {
  return (url: string) =>
    url === "/api/auth/logout"
      ? jsonResponse({ provider_logout_url: providerLogoutUrl })
      : jsonResponse({}, 404);
}

function renderAt(path: string) {
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  render(<RouterProvider router={router} />);
  return router;
}

/**
 * Waits until the status message has `text`. Right after the session ends, the status shown may
 * still be the investigation list's loading state, so the first status found is not enough.
 */
async function expectStatus(text: string) {
  await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(text));
}

/**
 * Simulates a reload or a later visit in the same browser: the application starts again without a
 * valid session, and only what the browser stored survives.
 */
function reloadAt(path: string, handler?: Parameters<typeof mockApi>[1]) {
  cleanup();
  const fetchMock = mockApi(null, handler);
  renderAt(path);
  return fetchMock;
}

function providerSignOutButton() {
  return screen.getByRole("button", { name: "Sign out of your identity provider" });
}

function logoutButton() {
  // The sidebar and the mobile header both render a logout button; jsdom applies no CSS.
  return screen.getAllByRole("button", { name: "Log out" })[0];
}

describe("session handling", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.mocked(navigateTo).mockReset();
  });

  it("sends engineers without a session to the login page", async () => {
    mockApi(null);

    const router = renderAt("/investigations");

    const signIn = await screen.findByRole("link", { name: "Sign in" });
    expect(signIn).toHaveAttribute("href", "/api/auth/login");
    expect(router.state.location.pathname).toBe("/login");
    expect(screen.queryByRole("navigation", { name: "Main" })).not.toBeInTheDocument();
  });

  it("shows the signed-in engineer and skips the login page", async () => {
    mockApi();

    const router = renderAt("/login");

    expect(await screen.findByRole("heading", { name: "Investigations" })).toBeInTheDocument();
    expect(router.state.location.pathname).toBe("/investigations");
    expect(screen.getByText("Alice Moreau")).toBeInTheDocument();
  });

  it("logs out with the CSRF token and returns to the login page", async () => {
    const fetchMock = mockApi(ALICE_SESSION, logoutResponse());
    const router = renderAt("/investigations");
    await screen.findByText("Alice Moreau");

    await userEvent.click(logoutButton());

    // Without a provider logout URL, only the application session has ended.
    await expectStatus(
      "You have logged out of this application. You may still be signed in with your identity provider.",
    );
    expect(router.state.location.pathname).toBe("/login");
    const logoutCall = fetchMock.mock.calls.find(([url]) => url === "/api/auth/logout");
    expect(logoutCall?.[1]).toMatchObject({
      method: "POST",
      headers: { "X-CSRF-Token": "csrf-alice" },
    });
    expect(navigateTo).not.toHaveBeenCalled();
  });

  it("ends the identity provider session after logging out", async () => {
    mockApi(ALICE_SESSION, logoutResponse(PROVIDER_LOGOUT_URL));
    renderAt("/investigations");
    await screen.findByText("Alice Moreau");

    await userEvent.click(logoutButton());

    await vi.waitFor(() => expect(navigateTo).toHaveBeenCalledWith(PROVIDER_LOGOUT_URL));
  });

  it("does not follow a provider logout URL that is not a web address", async () => {
    mockApi(ALICE_SESSION, logoutResponse("javascript:alert(1)"));
    renderAt("/investigations");
    await screen.findByText("Alice Moreau");

    await userEvent.click(logoutButton());

    await expectStatus("You have logged out of this application.");
    expect(navigateTo).not.toHaveBeenCalled();
  });

  it("shows a generic message when sign-in failed", async () => {
    mockApi(null);

    renderAt("/login?error=login_failed");

    expect(await screen.findByRole("alert")).toHaveTextContent("Sign-in failed. Try again");
    expect(screen.getByRole("link", { name: "Sign in" })).toHaveAttribute(
      "href",
      "/api/auth/login",
    );
  });

  it("confirms the logout when the identity provider returns to the login page", async () => {
    mockApi(null);

    renderAt("/login?logged_out=1");

    // Not by role: the loading state shown while the session is checked is also a status.
    expect(await screen.findByText("Returned from identity provider logout.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /identity provider/ })).not.toBeInTheDocument();
  });

  it("ends the provider session after the application session expired", async () => {
    const fetchMock = mockApi(ALICE_SESSION, (url) =>
      url === "/api/auth/logout"
        ? jsonResponse({ provider_logout_url: PROVIDER_LOGOUT_URL })
        : jsonResponse({ detail: "Not authenticated." }, 401),
    );
    renderAt("/investigations");
    await screen.findByText("Alice Moreau");
    await apiRequest("/investigations").catch(() => undefined);
    await expectStatus("Your session has ended.");

    await userEvent.click(
      screen.getByRole("button", { name: "Sign out of your identity provider" }),
    );

    await vi.waitFor(() => expect(navigateTo).toHaveBeenCalledWith(PROVIDER_LOGOUT_URL));
    const logoutCall = fetchMock.mock.calls.find(([url]) => url === "/api/auth/logout");
    expect(logoutCall?.[1]?.headers).not.toHaveProperty("X-CSRF-Token");
  });

  it("does not claim a provider logout after expiry when the provider has none", async () => {
    mockApi(ALICE_SESSION, (url) =>
      url === "/api/auth/logout"
        ? jsonResponse({ provider_logout_url: null })
        : jsonResponse({ detail: "Not authenticated." }, 401),
    );
    renderAt("/investigations");
    await screen.findByText("Alice Moreau");
    await apiRequest("/investigations").catch(() => undefined);

    await userEvent.click(
      await screen.findByRole("button", { name: "Sign out of your identity provider" }),
    );

    await expectStatus("You may still be signed in with your identity provider.");
    expect(navigateTo).not.toHaveBeenCalled();
  });

  it("keeps the session when logging out fails", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    mockApi(ALICE_SESSION, () => jsonResponse({ detail: "Unavailable" }, 503));
    renderAt("/investigations");
    await screen.findByText("Alice Moreau");

    await userEvent.click(logoutButton());

    expect(
      await screen.findAllByRole("button", { name: "Log out failed, try again" }),
    ).not.toHaveLength(0);
    expect(screen.getByText("Alice Moreau")).toBeInTheDocument();
  });

  it("asks the engineer to sign in again when the session expires", async () => {
    mockApi(ALICE_SESSION, () => jsonResponse({ detail: "Not authenticated." }, 401));
    const router = renderAt("/investigations");
    await screen.findByText("Alice Moreau");

    await apiRequest("/investigations").catch(() => undefined);

    await expectStatus("Your session has ended.");
    expect(router.state.location.pathname).toBe("/login");
    expect(
      screen.getByRole("button", { name: "Sign out of your identity provider" }),
    ).toBeInTheDocument();
  });

  it("still offers provider sign-out after a reload following expiry", async () => {
    mockApi(ALICE_SESSION, () => jsonResponse({ detail: "Not authenticated." }, 401));
    renderAt("/investigations");
    await screen.findByText("Alice Moreau");
    await apiRequest("/investigations").catch(() => undefined);
    await expectStatus("Your session has ended.");

    const fetchMock = reloadAt("/investigations", logoutResponse(PROVIDER_LOGOUT_URL));

    await expectStatus("Your session has ended.");
    await userEvent.click(providerSignOutButton());
    await vi.waitFor(() => expect(navigateTo).toHaveBeenCalledWith(PROVIDER_LOGOUT_URL));
    const logoutCall = fetchMock.mock.calls.find(([url]) => url === "/api/auth/logout");
    expect(logoutCall?.[1]?.headers).not.toHaveProperty("X-CSRF-Token");
  });

  it("does not offer provider sign-out when this browser has not signed in", async () => {
    mockApi(null);

    renderAt("/login");

    await screen.findByRole("link", { name: "Sign in" });
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /identity provider/ })).not.toBeInTheDocument();
  });

  it("still offers provider sign-out after an abandoned provider logout", async () => {
    mockApi(ALICE_SESSION, logoutResponse(PROVIDER_LOGOUT_URL));
    renderAt("/investigations");
    await screen.findByText("Alice Moreau");
    await userEvent.click(logoutButton());
    await vi.waitFor(() => expect(navigateTo).toHaveBeenCalledWith(PROVIDER_LOGOUT_URL));

    // The engineer leaves the provider's logout confirmation, then reloads the application.
    reloadAt("/investigations", logoutResponse(PROVIDER_LOGOUT_URL));
    await expectStatus("Your session has ended.");
    expect(providerSignOutButton()).toBeInTheDocument();

    // A later visit, also after provider sign-out was handed off again and abandoned.
    await userEvent.click(providerSignOutButton());
    await vi.waitFor(() => expect(navigateTo).toHaveBeenCalledTimes(2));
    reloadAt("/login");
    await expectStatus("Your session has ended.");
    expect(providerSignOutButton()).toBeInTheDocument();
  });

  it("still offers provider sign-out after logging out without a provider logout URL", async () => {
    mockApi(ALICE_SESSION, logoutResponse(null));
    renderAt("/investigations");
    await screen.findByText("Alice Moreau");
    await userEvent.click(logoutButton());
    await expectStatus("You have logged out of this application.");

    // For example, the provider metadata was unavailable at logout but is available now.
    reloadAt("/login");

    await expectStatus("Your session has ended.");
    expect(providerSignOutButton()).toBeInTheDocument();
  });

  it("offers provider sign-out again after the identity provider returns from logout", async () => {
    mockApi(ALICE_SESSION, logoutResponse(PROVIDER_LOGOUT_URL));
    renderAt("/investigations");
    await screen.findByText("Alice Moreau");
    await userEvent.click(logoutButton());
    await vi.waitFor(() => expect(navigateTo).toHaveBeenCalledWith(PROVIDER_LOGOUT_URL));

    // The return address can be opened without a logout, so it proves nothing.
    reloadAt("/login?logged_out=1");

    expect(await screen.findByText("Returned from identity provider logout.")).toBeInTheDocument();
    expect(screen.queryByText(/Your session has ended/)).not.toBeInTheDocument();
    expect(providerSignOutButton()).toBeInTheDocument();
  });

  it("offers a retry when the session cannot be checked", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const fetchMock = vi.fn().mockResolvedValueOnce(jsonResponse({ detail: "Down" }, 503));
    fetchMock.mockResolvedValue(jsonResponse(ALICE_SESSION));
    vi.stubGlobal("fetch", fetchMock);
    renderAt("/investigations");

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Sign-in is temporarily unavailable",
    );
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));

    expect(await screen.findByRole("heading", { name: "Investigations" })).toBeInTheDocument();
  });
});
