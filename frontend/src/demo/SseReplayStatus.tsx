import {
  CircleCheck,
  CircleDashed,
  CircleX,
  RefreshCw,
  TriangleAlert,
  Wifi,
  WifiOff,
  type LucideIcon,
} from "lucide-react";
import { RECOVERED_LABEL } from "../components/ActivityPanel";
import type { StreamConnection } from "../investigations/events";
import { cn } from "../lib/cn";
import { connectionDetail, plural } from "./sseReplay";
import { MAX_INTERRUPTION_MS, type ProbeState, type SseReplayProgress } from "./useSseReplay";

interface Indicator {
  icon: LucideIcon;
  label: string;
  /** Border, background, and text color. */
  tone: string;
  details: string[];
}

const TONES = {
  neutral: "border-border text-muted",
  amber: "border-warning/40 bg-warning/10 text-warning",
  red: "border-danger/40 bg-danger/10 text-danger",
  blue: "border-accent/40 bg-accent/10 text-accent",
  green: "border-success/40 bg-success/10 text-success",
};

/** What the API reported while the stream was closed. */
function probeDetail(probe: ProbeState): string {
  if (probe.resumedWithout === "finished") {
    return "The investigation finished without storing more evidence";
  }
  if (probe.resumedWithout === "time_limit") {
    return `No evidence was stored within ${plural(MAX_INTERRUPTION_MS / 60_000, "minute")}`;
  }
  if (probe.missed === null) {
    return probe.stale ? "Checking the server again…" : "Checking the server for new evidence…";
  }
  const missed =
    probe.missed === 0
      ? "No new evidence on the server yet"
      : `Server confirmed ${plural(probe.missed, "missed evidence event")}`;
  return probe.stale ? `${missed} · checking again…` : missed;
}

function verifiedIndicator(
  progress: Extract<SseReplayProgress, { stage: "verified" }>,
  connection: StreamConnection,
): Indicator {
  const { outcome, probe } = progress;
  const now = connectionDetail(connection);
  switch (outcome.kind) {
    case "recovered":
      return {
        icon: CircleCheck,
        label: "Missed evidence recovered",
        tone: TONES.green,
        details: [
          probeDetail(probe),
          `${plural(outcome.evidenceIds.length, "evidence event")} recovered · marked “${RECOVERED_LABEL}” in Activity`,
          now,
        ],
      };
    case "nothing_missed":
      return {
        icon: Wifi,
        label: "No missed evidence",
        tone: TONES.neutral,
        details: [probeDetail(probe), now],
      };
    case "incomplete":
      return {
        icon: TriangleAlert,
        label: "Recovery not verified",
        tone: TONES.amber,
        details: [
          `Server confirmed ${outcome.confirmed} · received ${outcome.replayed} after reconnecting`,
          now,
        ],
      };
    case "not_cursor_replay":
      return {
        icon: TriangleAlert,
        label: "Recovery not verified",
        tone: TONES.amber,
        details: ["The stream resent evidence this page had already received", now],
      };
    case "stream_lost":
      return {
        icon: TriangleAlert,
        label: "Connection lost while recovering",
        tone: TONES.amber,
        details: [now],
      };
  }
}

function indicatorFor(progress: SseReplayProgress, connection: StreamConnection): Indicator {
  switch (progress.stage) {
    case "waiting":
      return {
        icon: CircleDashed,
        label: "Waiting to interrupt",
        tone: TONES.neutral,
        details: ["Waiting for diagnostic tool evidence", connectionDetail(connection)],
      };
    case "finished":
      return {
        icon: TriangleAlert,
        label: "Not demonstrated",
        tone: TONES.amber,
        details: ["The investigation finished before the connection was interrupted"],
      };
    case "interrupted":
      return {
        icon: WifiOff,
        label: "Connection interrupted",
        tone: TONES.amber,
        details: ["Evidence received so far stays in Activity", probeDetail(progress.probe)],
      };
    case "resuming":
      return {
        icon: RefreshCw,
        label: "Reconnecting",
        tone: TONES.blue,
        details: [
          "Asking the server for only the evidence this page missed",
          probeDetail(progress.probe),
        ],
      };
    case "verified":
      return verifiedIndicator(progress, connection);
    case "failed":
      return {
        icon: CircleX,
        label: "Demonstration stopped",
        tone: TONES.red,
        details: [connectionDetail(connection)],
      };
  }
}

interface SseReplayStatusProps {
  progress: SseReplayProgress;
  /** The page's stream connection now, so the status never claims a connection it lacks. */
  connection: StreamConnection;
}

/**
 * A compact live indicator of the connection and the recovery of missed evidence, shown in every
 * step of the tour. It shows only what this page's stream received and what the API reported;
 * green appears only once the recovery of the missed evidence was verified.
 */
export function SseReplayStatus({ progress, connection }: SseReplayStatusProps) {
  const { icon: Icon, label, tone, details } = indicatorFor(progress, connection);
  return (
    <p
      role="status"
      aria-label="Connection status"
      className={cn("flex items-start gap-2 rounded-md border px-3 py-1.5", tone)}
    >
      <Icon aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
      <span className="min-w-0">
        <span className="block font-medium">{label}</span>
        {details.map((detail) => (
          // On its own line; the space keeps the lines apart for screen readers.
          <span key={detail} className="block opacity-80 wrap-anywhere">
            {" "}
            {detail}
          </span>
        ))}
      </span>
    </p>
  );
}
