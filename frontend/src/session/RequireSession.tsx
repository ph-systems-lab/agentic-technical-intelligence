import { CircleAlert } from "lucide-react";
import type { ReactNode } from "react";
import { Navigate } from "react-router";
import { LoadingState } from "../components/LoadingState";
import { Button } from "../components/ui/button";
import { useSession } from "./session";

/** Renders its children only for a signed-in engineer; otherwise sends them to the login page. */
export function RequireSession({ children }: { children: ReactNode }) {
  const { state, retry } = useSession();

  switch (state.status) {
    case "loading":
      return <LoadingState label="Checking your session…" />;
    case "unauthenticated":
      return <Navigate to="/login" replace />;
    case "unavailable":
      return (
        <div role="alert" className="flex flex-col items-start gap-4 p-8">
          <div className="flex items-center gap-2 text-base font-medium">
            <CircleAlert aria-hidden="true" className="size-5 text-danger" />
            Sign-in is temporarily unavailable
          </div>
          <p className="text-muted">Your session could not be checked. Try again in a moment.</p>
          <Button onClick={retry}>Try again</Button>
        </div>
      );
    case "authenticated":
      return children;
  }
}
