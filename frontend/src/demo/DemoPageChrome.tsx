import { ChevronRight, CircleAlert } from "lucide-react";
import { Link } from "react-router";
import { DEMO_MODE_PATH } from "../components/layout/navigation";
import { Button } from "../components/ui/button";
import { buttonClasses } from "../components/ui/button-classes";
import type { DemoAccess } from "./access";

/** Why a demonstration page cannot be shown, for every access result other than `available`. */
export type UnavailableAccess = Exclude<DemoAccess, "loading" | "available">;

const UNAVAILABLE_NOTICES: Record<UnavailableAccess, string> = {
  forbidden: "Your account is not authorized to run demonstrations.",
  disabled: "Demo mode is not enabled in this environment.",
  error: "Demo mode availability could not be checked. Try again later.",
};

/** The breadcrumb of a demonstration's page, below Demo mode. */
export function DemoBreadcrumb({ current }: { current: string }) {
  return (
    <nav aria-label="Breadcrumb" className="flex items-center gap-1.5">
      <Link to={DEMO_MODE_PATH} className="hover:text-foreground">
        Demo mode
      </Link>
      <ChevronRight aria-hidden="true" className="size-3.5" />
      <span aria-current="page">{current}</span>
    </nav>
  );
}

export function BackToDemoMode() {
  return (
    <Link to={DEMO_MODE_PATH} className={buttonClasses("ghost")}>
      Back to Demo mode
    </Link>
  );
}

/** Explains why a demonstration's page cannot be shown, with a retry after a failed check. */
export function DemoUnavailable({
  access,
  onRetry,
}: {
  access: UnavailableAccess;
  onRetry: () => void;
}) {
  return (
    <div className="flex flex-col items-start gap-4">
      <p role="status" className="flex items-start gap-2 text-muted">
        <CircleAlert aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
        {UNAVAILABLE_NOTICES[access]}
      </p>
      <div className="flex items-center gap-2">
        {access === "error" && <Button onClick={onRetry}>Try again</Button>}
        <BackToDemoMode />
      </div>
    </div>
  );
}
