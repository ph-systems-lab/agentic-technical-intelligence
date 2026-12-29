import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { ApiError, apiRequest, onUnauthorized } from "../lib/api";
import { navigateTo } from "../lib/navigation";
import { hasSignedInBefore, rememberSignIn } from "./signInHistory";
import {
  fetchCurrentSession,
  SessionContext,
  type LogoutResult,
  type SessionState,
} from "./session";

function isUnauthorized(error: unknown): boolean {
  return error instanceof ApiError && error.status === 401;
}

function isWebUrl(url: string): boolean {
  try {
    return ["http:", "https:"].includes(new URL(url).protocol);
  } catch {
    return false;
  }
}

/**
 * Loads the session from `GET /auth/me` and keeps it current. When any API request is rejected
 * with `401`, the session is treated as expired, so the engineer is asked to sign in again.
 */
export function SessionProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<SessionState>({ status: "loading" });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    fetchCurrentSession(controller.signal).then(
      (session) => {
        rememberSignIn();
        setState({ status: "authenticated", session });
      },
      (error: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        if (isUnauthorized(error)) {
          // A session from an earlier visit has ended; its provider session may remain.
          const reason = hasSignedInBefore() ? "expired" : undefined;
          setState({ status: "unauthenticated", reason });
        } else {
          console.error("Session check failed", error);
          setState({ status: "unavailable" });
        }
      },
    );
    return () => controller.abort();
  }, [attempt]);

  useEffect(
    () =>
      onUnauthorized(() =>
        setState((current) =>
          current.status === "authenticated"
            ? { status: "unauthenticated", reason: "expired" }
            : current,
        ),
      ),
    [],
  );

  const csrfToken = state.status === "authenticated" ? state.session.csrf_token : undefined;

  const logout = useCallback(async () => {
    // Without a session there is no CSRF token; the API then ends only the provider session.
    const { provider_logout_url: providerLogoutUrl } = await apiRequest<LogoutResult>(
      "/auth/logout",
      { method: "POST", csrfToken },
    );
    if (providerLogoutUrl && isWebUrl(providerLogoutUrl)) {
      // The provider ends its session and sends the browser back to the login page.
      navigateTo(providerLogoutUrl);
      return;
    }
    // Only the application session has ended; the provider may still remember the engineer.
    setState({ status: "unauthenticated", reason: "logged-out" });
  }, [csrfToken]);

  const retry = useCallback(() => {
    setState({ status: "loading" });
    setAttempt((value) => value + 1);
  }, []);

  const value = useMemo(() => ({ state, logout, retry }), [state, logout, retry]);
  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}
