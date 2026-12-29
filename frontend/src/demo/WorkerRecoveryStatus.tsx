import {
  CircleCheck,
  CircleDashed,
  CircleDot,
  CircleX,
  OctagonPause,
  RotateCcw,
  TriangleAlert,
  type LucideIcon,
} from "lucide-react";
import { useEffect, useState } from "react";
import { cn } from "../lib/cn";
import type { WorkerRecoveryProgress } from "./useWorkerRecovery";
import type { ReceivedAt, RecoveryPhase, WorkerRecovery } from "./workerRecovery";

interface Indicator {
  icon: LucideIcon;
  label: string;
  /** Border, background, and text color. */
  tone: string;
  detail?: string;
  /** The interrupted attempt's lease, as the API reported it, to count down to. */
  lease?: { expiresAt: string; received: ReceivedAt | undefined } | null;
}

const TONES = {
  neutral: "border-border text-muted",
  amber: "border-warning/40 bg-warning/10 text-warning",
  red: "border-danger/40 bg-danger/10 text-danger",
  blue: "border-accent/40 bg-accent/10 text-accent",
  green: "border-success/40 bg-success/10 text-success",
};

const WAITING: Indicator = {
  icon: CircleDashed,
  label: "Waiting for interruption",
  tone: TONES.neutral,
};

const NOT_INTERRUPTED: Indicator = {
  icon: TriangleAlert,
  label: "Not interrupted",
  tone: TONES.amber,
};

const timeFormat = new Intl.DateTimeFormat(undefined, { timeStyle: "medium" });

function acknowledgment(recovery: WorkerRecovery): string {
  const at = recovery.interrupted_at ? new Date(recovery.interrupted_at) : null;
  const time = at && !Number.isNaN(at.getTime()) ? ` at ${timeFormat.format(at)}` : "";
  return `Attempt ${recovery.interrupted_attempt}${time}`;
}

function phaseIndicator(recovery: WorkerRecovery): Indicator {
  const phases: Record<RecoveryPhase, Indicator> = {
    requested: { icon: CircleDot, label: "Interruption requested", tone: TONES.amber },
    // The confirmed fact: which attempt recorded the interruption, and when.
    interrupted: {
      icon: OctagonPause,
      label: "Interruption acknowledged",
      detail: acknowledgment(recovery),
      lease: recovery.lease_expires_at
        ? { expiresAt: recovery.lease_expires_at, received: recovery.received }
        : null,
      tone: TONES.red,
    },
    reclaimed: {
      icon: RotateCcw,
      label: "Recovery in progress",
      detail: `Attempt ${recovery.current_attempt} is running`,
      tone: TONES.blue,
    },
    recovered: { icon: CircleCheck, label: "Recovered", tone: TONES.green },
    recovery_failed: { icon: CircleX, label: "Recovery failed", tone: TONES.red },
    not_interrupted: NOT_INTERRUPTED,
  };
  return phases[recovery.phase];
}

/**
 * Shows a phase that may have changed since: neutral, marked as last known, and without a
 * countdown, which could otherwise run past a reclaim the browser has not heard about.
 */
function lastKnown(recovery: WorkerRecovery, note: string): Indicator {
  const { icon, label } = phaseIndicator(recovery);
  return { icon, label, detail: `Last known · ${note}`, tone: TONES.neutral };
}

/**
 * The lease's expiry on the browser's monotonic clock, measured against the server's clock from
 * the response's `Date` header, so a fast or slow browser clock does not matter. `null` without a
 * server time. It is an estimate that may lag the actual expiry: the response's latency, the
 * header's whole seconds, and the once-a-second display update can each delay it.
 */
function leaseDeadline(expiresAt: string, received: ReceivedAt | undefined): number | null {
  const expiry = Date.parse(expiresAt);
  if (!received || received.serverTime === null || Number.isNaN(expiry)) {
    return null;
  }
  return received.monotonic + (expiry - received.serverTime);
}

interface LeaseCountdownProps {
  /** The deadline the latest response gives, or `null` if it had no valid `Date` header. */
  candidate: number | null;
  /** When that response arrived, on the monotonic clock. */
  receivedAt: number;
}

/**
 * Counts down to the lease expiry the API reported, ticking locally without requests, and stops
 * at expiry. Expiry does not start the recovery: a worker must still claim the job, and only the
 * API reports that it did. The first valid deadline for the lease is kept, so later responses,
 * whose `Date` headers round differently, do not make it jump.
 */
function LeaseCountdown({ candidate, receivedAt }: LeaseCountdownProps) {
  const [deadline, setDeadline] = useState(candidate);
  const [now, setNow] = useState(() => performance.now());
  if (deadline === null && candidate !== null) {
    // The lease's earlier responses had no valid `Date` header; adopts this first valid one,
    // measured from when its response arrived.
    setDeadline(candidate);
    setNow(receivedAt);
  }
  const expired = deadline !== null && now >= deadline;
  useEffect(() => {
    if (deadline === null || expired) {
      return;
    }
    const timer = setInterval(() => setNow(performance.now()), 1000);
    return () => clearInterval(timer);
  }, [deadline, expired]);
  let text = "Waiting for the lease to expire";
  if (deadline !== null) {
    text = expired
      ? "Waiting for a worker to claim the job"
      : `Lease expires in ${Math.ceil((deadline - now) / 1000)}s`;
  }
  return (
    // Hidden from screen readers, so the status is not announced again every second.
    <span aria-hidden="true" className="block tabular-nums opacity-80">
      {text}
    </span>
  );
}

/**
 * The indicator for the demonstration's progress, or `null` when the popover's text explains a
 * problem with no recovery phase to show, such as a refused request.
 */
function indicatorFor(
  progress: WorkerRecoveryProgress,
  recovery: WorkerRecovery | null,
): Indicator | null {
  switch (progress.stage) {
    case "tracking":
      if (progress.stale) {
        return lastKnown(progress.recovery, "checking again…");
      }
      if (progress.timedOut) {
        return lastKnown(progress.recovery, "no longer updating");
      }
      return phaseIndicator(progress.recovery);
    case "failed":
      return progress.reason === "error" && recovery
        ? lastKnown(recovery, "could not be read")
        : null;
    case "missed":
      return NOT_INTERRUPTED;
    case "checking":
    case "waiting":
    case "requesting":
      return WAITING;
    default:
      return null;
  }
}

interface WorkerRecoveryStatusProps {
  progress: WorkerRecoveryProgress;
  /** The last recovery state read from the API, kept when a later read fails. */
  recovery: WorkerRecovery | null;
}

/**
 * A compact live indicator of the worker recovery, shown in every step of its tour. It shows only
 * what the API last reported, and changes as soon as the API reports a new phase, whichever step
 * is shown. A phase that may be out of date is marked as last known.
 */
export function WorkerRecoveryStatus({ progress, recovery }: WorkerRecoveryStatusProps) {
  const indicator = indicatorFor(progress, recovery);
  if (!indicator) {
    return null;
  }
  const { icon: Icon, label, detail, tone, lease } = indicator;
  return (
    <p
      role="status"
      aria-label="Recovery status"
      className={cn("flex items-start gap-2 rounded-md border px-3 py-1.5", tone)}
    >
      <Icon aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
      <span className="min-w-0">
        <span className="block font-medium">{label}</span>
        {/* On its own line; the space keeps the two apart for screen readers. */}
        {detail && <span className="block opacity-80"> {detail}</span>}
        {lease && (
          // Remounted for a new lease, so its deadline is measured from that lease's responses.
          <LeaseCountdown
            key={lease.expiresAt}
            candidate={leaseDeadline(lease.expiresAt, lease.received)}
            receivedAt={lease.received?.monotonic ?? 0}
          />
        )}
      </span>
    </p>
  );
}
