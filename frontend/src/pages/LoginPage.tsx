import { Layers, LogIn } from "lucide-react";
import { useState } from "react";
import { Navigate, useSearchParams } from "react-router";
import { LoadingState } from "../components/LoadingState";
import { Button } from "../components/ui/button";
import { buttonClasses } from "../components/ui/button-classes";
import { LOGIN_URL, useSession, type SignedOutReason } from "../session/session";

const reasonMessages: Record<SignedOutReason, string> = {
  "logged-out":
    "You have logged out of this application. You may still be signed in with your identity provider.",
  expired: "Your session has ended. Sign in again to continue.",
};
/** Shown when the browser arrives from the provider logout redirect; this does not prove logout. */
const PROVIDER_LOGGED_OUT_MESSAGE = "Returned from identity provider logout.";

/** Set by the API when a sign-in fails; the reason is logged on the server only. */
const LOGIN_ERROR_PARAM = "error";
/** Set by the identity provider's redirect after it ends its session at logout. */
const LOGGED_OUT_PARAM = "logged_out";

/**
 * Ends the identity provider session, if any, after the application session of this browser ended.
 */
function ProviderSignOut() {
  const { logout } = useSession();
  const [pending, setPending] = useState(false);
  const [failed, setFailed] = useState(false);

  async function handleClick() {
    setPending(true);
    setFailed(false);
    try {
      await logout();
    } catch (error) {
      console.error("Provider sign-out failed", error);
      setFailed(true);
      setPending(false);
    }
  }

  return (
    <div className="flex flex-col gap-2">
      <Button variant="ghost" onClick={handleClick} disabled={pending}>
        Sign out of your identity provider
      </Button>
      {failed && (
        <p role="alert" className="text-danger">
          Could not sign out. Try again.
        </p>
      )}
    </div>
  );
}

export default function LoginPage() {
  const { state } = useSession();
  const [searchParams] = useSearchParams();

  if (state.status === "loading") {
    return <LoadingState label="Checking your session…" />;
  }
  if (state.status === "authenticated") {
    return <Navigate to="/investigations" replace />;
  }
  const loginFailed = searchParams.has(LOGIN_ERROR_PARAM);
  const reason = state.status === "unauthenticated" ? state.reason : undefined;
  // After a provider logout, a browser that signed in before also has the reason "expired".
  const message = searchParams.has(LOGGED_OUT_PARAM)
    ? PROVIDER_LOGGED_OUT_MESSAGE
    : reason && reasonMessages[reason];

  return (
    <main className="flex min-h-full items-center justify-center px-4 py-10">
      <div className="flex w-full max-w-sm flex-col gap-6 rounded-lg border border-border bg-panel p-8">
        <div className="flex items-center gap-2 font-medium">
          <Layers aria-hidden="true" className="size-4 text-muted" />
          Technical Intelligence
        </div>
        <div className="flex flex-col gap-2">
          <h1 className="text-2xl font-semibold tracking-tight">Sign in</h1>
          <p className="text-muted">Sign in with your organization account to continue.</p>
        </div>
        {loginFailed ? (
          <p role="alert" className="rounded-md bg-elevated px-3 py-2">
            Sign-in failed. Try again, or contact your administrator if the problem continues.
          </p>
        ) : (
          message && (
            <p role="status" className="rounded-md bg-elevated px-3 py-2">
              {message}
            </p>
          )
        )}
        {/* A full-page navigation: the API redirects the browser to the identity provider. */}
        <a href={LOGIN_URL} className={buttonClasses("primary", "w-full")}>
          <LogIn aria-hidden="true" className="size-4" />
          Sign in
        </a>
        {reason === "expired" && <ProviderSignOut />}
      </div>
    </main>
  );
}
