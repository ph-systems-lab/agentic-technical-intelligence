import { CircleCheck, CircleDashed, CircleX } from "lucide-react";
import type { ReactNode } from "react";
import { Spinner } from "../components/ui/spinner";
import { cn } from "../lib/cn";
import { STATUS_LABELS, type InvestigationStatus } from "./investigations";

const BADGE_CLASSES: Record<InvestigationStatus, string> = {
  pending: "border-border text-muted",
  running: "border-border text-foreground",
  completed: "border-success/40 bg-success/10 text-success",
  failed: "border-danger/40 bg-danger/10 text-danger",
};

const ICON_CLASSES = "size-3.5 shrink-0";

const BADGE_ICONS: Record<InvestigationStatus, ReactNode> = {
  pending: <CircleDashed aria-hidden="true" className={ICON_CLASSES} />,
  running: <Spinner className={ICON_CLASSES} />,
  completed: <CircleCheck aria-hidden="true" className={ICON_CLASSES} />,
  failed: <CircleX aria-hidden="true" className={ICON_CLASSES} />,
};

/** An investigation's status as a labelled badge; the icon and text do not rely on color. */
export function StatusBadge({ status }: { status: InvestigationStatus }) {
  return (
    <span
      className={cn(
        "inline-flex shrink-0 items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-medium",
        BADGE_CLASSES[status],
      )}
    >
      {BADGE_ICONS[status]}
      {STATUS_LABELS[status]}
    </span>
  );
}
