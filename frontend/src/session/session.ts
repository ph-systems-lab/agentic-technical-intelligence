import { createContext, useContext } from "react";
import { apiRequest } from "../lib/api";

/** Where the browser goes to sign in; the API redirects it to the OIDC provider. */
export const LOGIN_URL = "/api/auth/login";

/** The signed-in engineer, as returned by `GET /auth/me`. */
export interface Engineer {
  id: string;
  email: string | null;
  display_name: string | null;
}

/** The current session, as returned by `GET /auth/me`. */
export interface CurrentSession {
  engineer: Engineer;
  /** Sent in the `X-CSRF-Token` header of state-changing requests. */
  csrf_token: string;
}

/** The result of `POST /auth/logout`. */
export interface LogoutResult {
  /** Where the browser ends its identity provider session, if the provider supports it. */
  provider_logout_url: string | null;
}

/**
 * Why there is no session: the engineer logged out of the application without ending the identity
 * provider session, or a session of this browser, from this visit or an earlier one, is no longer
 * valid. Neither says whether an identity provider session exists.
 */
export type SignedOutReason = "logged-out" | "expired";

export type SessionState =
  | { status: "loading" }
  | { status: "authenticated"; session: CurrentSession }
  | { status: "unauthenticated"; reason?: SignedOutReason }
  /** The session could not be checked, for example because the API is down. */
  | { status: "unavailable" };

export interface SessionContextValue {
  state: SessionState;
  /**
   * Ends the session on the server, then the identity provider session when the provider supports
   * it. Also works without a session, for example after it expired, to end only the provider
   * session. Rejects if the API could not log out.
   */
  logout: () => Promise<void>;
  /** Checks the session again after it was unavailable. */
  retry: () => void;
}

export const SessionContext = createContext<SessionContextValue | null>(null);

/** Returns the session state and actions; must be used inside `SessionProvider`. */
export function useSession(): SessionContextValue {
  const value = useContext(SessionContext);
  if (!value) {
    throw new Error("useSession must be used inside SessionProvider");
  }
  return value;
}

/** Returns the name to show for an engineer. */
export function engineerName(engineer: Engineer): string {
  return engineer.display_name ?? engineer.email ?? "Signed in";
}

export function fetchCurrentSession(signal?: AbortSignal): Promise<CurrentSession> {
  return apiRequest<CurrentSession>("/auth/me", { signal });
}
