import {
  Circle,
  CircleAlert,
  CircleCheck,
  CircleDashed,
  CircleDot,
  CircleX,
  ClipboardCheck,
  RotateCcw,
  ShieldCheck,
  TriangleAlert,
  WifiOff,
} from "lucide-react";
import { useState, type ReactNode } from "react";
import {
  isTerminalStatus,
  type InvestigationActivity,
  type StreamConnection,
  type WorkflowEvent,
} from "../investigations/events";
import {
  evidenceSourceLabel,
  isCustomerVerification,
  STATUS_LABELS,
  type EvidenceReference,
  type InvestigationDetail,
  type InvestigationStatus,
  type ValidationOutcome,
} from "../investigations/investigations";
import { cn } from "../lib/cn";
import { Button } from "./ui/button";
import { Spinner } from "./ui/spinner";

/** The investigation's current status, combining the persisted state with live progress. */
/** The label on evidence recovered after a reconnection, which the SSE Reconnection tour names. */
export const RECOVERED_LABEL = "Recovered after reconnecting";

export type ActivityInvestigation = Pick<
  InvestigationDetail,
  "status" | "customer_access_verified_at" | "created_at" | "updated_at" | "validation_outcome"
>;

export interface ActivityPanelProps {
  investigation: ActivityInvestigation;
  activity: InvestigationActivity;
  /** Opens the event stream again after it stopped. */
  onReconnect: () => void;
  /**
   * Evidence a resumed stream was verified to have replayed after an interruption, briefly
   * highlighted and labeled as recovered.
   */
  recoveredEvidence?: ReadonlySet<string>;
  /**
   * Whether the stream reported the final status before the finished investigation, with its
   * review outcome, was loaded. The final status entry then waits, so the outcome comes first.
   */
  awaitingFinalDetails?: boolean;
}

/** Includes seconds, since evidence is often collected seconds apart. */
const dateTimeFormat = new Intl.DateTimeFormat(undefined, {
  dateStyle: "medium",
  timeStyle: "medium",
});

function Timestamp({ value }: { value: string }) {
  const date = new Date(value);
  // Formatting an invalid date throws, so an unparsable timestamp is not shown.
  if (Number.isNaN(date.getTime())) {
    return null;
  }
  return <time dateTime={value}>{dateTimeFormat.format(date)}</time>;
}

interface TimelineEntry {
  key: string;
  icon: ReactNode;
  title: string;
  detail?: string;
  time: string | null;
  /** Value of the entry's `data-tour` attribute, for Demo Mode tours. */
  tour?: string;
  /** Whether the entry is evidence recovered after a reconnection. */
  recovered?: boolean;
}

const ICON_CLASSES = "mt-0.5 size-4 shrink-0";

/**
 * The last entry of an unfinished investigation while the stream is live: waiting for a worker, or
 * being investigated. Without a live stream the page cannot tell, so no entry is shown.
 */
function progressEntry(
  investigation: ActivityInvestigation,
  activity: InvestigationActivity,
): TimelineEntry | null {
  if (activity.connection !== "live" || isTerminalStatus(investigation.status)) {
    return null;
  }
  if (investigation.status === "pending") {
    return {
      key: "progress",
      icon: <CircleDashed aria-hidden="true" className={cn(ICON_CLASSES, "text-muted")} />,
      title: "Waiting to start…",
      time: null,
    };
  }
  return {
    key: "progress",
    icon: <Spinner className="mt-0.5 shrink-0 text-accent" />,
    title: "Investigating…",
    time: null,
  };
}

/** The customer verification: a security check, so not a target of the evidence tour steps. */
function verificationEntry(time: string | null): TimelineEntry {
  return {
    key: "customer-verified",
    icon: <ShieldCheck aria-hidden="true" className={cn(ICON_CLASSES, "text-muted")} />,
    title: "Customer access verified",
    detail: "The engineer's access to this customer was confirmed.",
    time,
  };
}

/** The timeline entry of a piece of diagnostic evidence. */
function evidenceEntry(evidence: EvidenceReference, recovered: boolean): TimelineEntry {
  const unavailable = evidence.outcome === "unavailable";
  return {
    key: evidence.id,
    detail: evidence.summary,
    time: evidence.observed_at,
    recovered,
    // Ordinary events use neutral markers; green is reserved for successful completion.
    icon: unavailable ? (
      <CircleAlert aria-hidden="true" className={cn(ICON_CLASSES, "text-muted")} />
    ) : (
      <Circle aria-hidden="true" className={cn(ICON_CLASSES, "text-muted")} />
    ),
    title: `${unavailable ? "Unavailable" : "Evidence collected"}: ${evidenceSourceLabel(evidence.source)}`,
    tour: "activity-evidence",
  };
}

/**
 * The workflow phases shown in Activity, in the order the workflow runs them. Each follows evidence
 * collection, so they are shown after all evidence in this order, not by storage time.
 */
const WORKFLOW_PHASES: readonly { kind: string; title: string }[] = [
  { kind: "diagnosis_started", title: "Preparing diagnosis" },
  { kind: "review_started", title: "Reviewing diagnosis" },
  { kind: "revision_started", title: "Revising diagnosis" },
  { kind: "revision_review_started", title: "Reviewing revised diagnosis" },
];

/**
 * The timeline entries of the workflow phases received, in workflow order. Unknown kinds are
 * ignored. Activity is best-effort, so a phase may be missing; nothing is inferred in its place.
 */
function workflowEntries(events: readonly WorkflowEvent[]): TimelineEntry[] {
  return WORKFLOW_PHASES.flatMap(({ kind, title }) =>
    events
      .filter((event) => event.kind === kind)
      .map((event) => ({
        key: event.id,
        icon: <CircleDot aria-hidden="true" className={cn(ICON_CLASSES, "text-muted")} />,
        title,
        time: event.created_at,
      })),
  );
}

/**
 * The review outcome of a finished investigation, from its `validation_outcome`. Nothing is shown
 * when no review was required, or for investigations finished before reviews existed.
 */
const REVIEW_OUTCOMES: Partial<Record<ValidationOutcome, Omit<TimelineEntry, "key" | "time">>> = {
  accepted: {
    icon: <ClipboardCheck aria-hidden="true" className={cn(ICON_CLASSES, "text-muted")} />,
    title: "Diagnosis passed review",
  },
  unavailable: {
    icon: <TriangleAlert aria-hidden="true" className={cn(ICON_CLASSES, "text-warning")} />,
    title: "Review unavailable",
    detail: "The diagnosis could not be independently reviewed.",
  },
  unsuccessful: {
    icon: <CircleAlert aria-hidden="true" className={cn(ICON_CLASSES, "text-muted")} />,
    title: "Review unsuccessful",
    detail: "No diagnosis passed review.",
  },
};

function reviewOutcomeEntry(investigation: ActivityInvestigation): TimelineEntry | null {
  const outcome = investigation.validation_outcome;
  const shown =
    outcome !== null && isTerminalStatus(investigation.status) && REVIEW_OUTCOMES[outcome];
  return shown ? { ...shown, key: "review-outcome", time: null } : null;
}

/**
 * Whether a worker started the investigation. A failed investigation may have been denied before it
 * started, so it counts as started only if something recorded during its execution shows it.
 */
function hasStarted(investigation: ActivityInvestigation, activity: InvestigationActivity) {
  return (
    investigation.status === "running" ||
    investigation.status === "completed" ||
    activity.startedAt !== null ||
    investigation.customer_access_verified_at !== null ||
    activity.evidence.length > 0
  );
}

/**
 * When the investigation started, if known: while it runs, its last change is its start. The start
 * time of a finished investigation is not stored, so it is known only if the stream reported it.
 */
function startTime(investigation: ActivityInvestigation, activity: InvestigationActivity) {
  return (
    activity.startedAt ?? (investigation.status === "running" ? investigation.updated_at : null)
  );
}

/**
 * Builds the timeline, oldest first: queued, started, the customer verification, the evidence in
 * storage order, the workflow phases after evidence collection and the review outcome, then the
 * final status or, while the investigation is unfinished, its progress.
 * Older investigations recorded the verification only as evidence, which is shown in its place
 * unless the verification time is known, so the verification appears once. The order is derived
 * rather than taken from arrival order, because a reconnecting stream replays evidence before
 * reporting the current status.
 */
function timelineEntries(
  investigation: ActivityInvestigation,
  activity: InvestigationActivity,
  recoveredEvidence: ReadonlySet<string> | undefined,
  awaitingFinalDetails: boolean,
): TimelineEntry[] {
  const entries: TimelineEntry[] = [
    {
      key: "queued",
      icon: <CircleDot aria-hidden="true" className={cn(ICON_CLASSES, "text-muted")} />,
      title: "Queued",
      time: investigation.created_at,
    },
  ];
  if (hasStarted(investigation, activity)) {
    entries.push({
      key: "started",
      icon: <CircleDot aria-hidden="true" className={cn(ICON_CLASSES, "text-muted")} />,
      title: "Started",
      time: startTime(investigation, activity),
    });
  }
  const verifiedAt = investigation.customer_access_verified_at;
  if (verifiedAt) {
    entries.push(verificationEntry(verifiedAt));
  }
  for (const evidence of activity.evidence) {
    if (!isCustomerVerification(evidence.source)) {
      entries.push(evidenceEntry(evidence, recoveredEvidence?.has(evidence.id) ?? false));
    } else if (!verifiedAt) {
      entries.push(verificationEntry(evidence.observed_at));
    }
  }
  entries.push(...workflowEntries(activity.workflowEvents));
  const outcome = reviewOutcomeEntry(investigation);
  if (outcome) {
    entries.push(outcome);
  }
  if (isTerminalStatus(investigation.status) && !awaitingFinalDetails) {
    const failed = investigation.status === "failed";
    entries.push({
      key: "end",
      icon: failed ? (
        <CircleX aria-hidden="true" className={cn(ICON_CLASSES, "text-danger")} />
      ) : (
        <CircleCheck aria-hidden="true" className={cn(ICON_CLASSES, "text-success")} />
      ),
      title: STATUS_LABELS[investigation.status],
      time: investigation.updated_at,
    });
  }
  const progress = progressEntry(investigation, activity);
  if (progress) {
    entries.push(progress);
  }
  return entries;
}

type ConnectionProblem = Exclude<StreamConnection, "live" | "ended" | "interrupted">;

const CONNECTION_MESSAGES: Record<ConnectionProblem, string> = {
  connecting: "Connecting to live updates…",
  reconnecting: "Connection lost. Reconnecting…",
  stopped: "Live updates stopped.",
};

/**
 * Shown above the timeline while a demonstration has deliberately closed the stream, so the
 * interruption is noticed even when the timeline is long.
 */
function InterruptionNotice() {
  return (
    <div className="flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 px-3 py-2">
      <WifiOff aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-warning" />
      <div className="min-w-0">
        <p className="font-medium text-warning">Live connection interrupted</p>
        <p className="text-muted">
          This browser is not receiving updates. The investigation keeps running on the server, and
          evidence stored meanwhile is replayed when the connection resumes.
        </p>
      </div>
    </div>
  );
}

function ConnectionStatus({
  connection,
  onReconnect,
}: {
  connection: StreamConnection;
  onReconnect: () => void;
}) {
  // A live or ended stream needs no message; the timeline shows the progress. An interrupted one
  // is explained above the timeline.
  if (connection === "live" || connection === "ended" || connection === "interrupted") {
    return null;
  }
  return (
    // Not a live region: `ActivityAnnouncer` announces connection changes once for the page.
    <div className="flex flex-col items-start gap-2 text-muted">
      <p>{CONNECTION_MESSAGES[connection]}</p>
      {connection === "stopped" && (
        <Button variant="secondary" onClick={onReconnect}>
          Reconnect
        </Button>
      )}
    </div>
  );
}

/**
 * A timeline of the investigation's progress, oldest first; new activity appears at the bottom.
 * The investigation's status is shown in the page header. Only stored evidence summaries are
 * shown, never tool results or model reasoning.
 */
export function ActivityPanelContent({
  investigation,
  activity,
  onReconnect,
  recoveredEvidence,
  awaitingFinalDetails = false,
}: ActivityPanelProps) {
  const entries = timelineEntries(investigation, activity, recoveredEvidence, awaitingFinalDetails);
  return (
    <div className="flex flex-col gap-6">
      {activity.connection === "interrupted" && <InterruptionNotice />}
      <ol aria-label="Activity timeline" className="flex flex-col gap-4">
        {entries.map((entry) => (
          <li
            key={entry.key}
            data-tour={entry.tour}
            className={cn(
              "relative flex gap-3",
              // A line joins each marker to the next one.
              "before:absolute before:top-6 before:-bottom-3.5 before:left-[7.5px] before:w-px before:bg-border last:before:hidden",
              entry.recovered && "rounded-md motion-safe:animate-recovered",
            )}
          >
            {entry.icon}
            <div className="min-w-0">
              <p className="font-medium">{entry.title}</p>
              {entry.detail && <p className="text-muted wrap-anywhere">{entry.detail}</p>}
              {entry.recovered && (
                <p className="flex items-center gap-1 text-muted">
                  <RotateCcw aria-hidden="true" className="size-3 shrink-0 text-success" />
                  {RECOVERED_LABEL}
                </p>
              )}
              {entry.time && (
                <p className="text-muted">
                  <Timestamp value={entry.time} />
                </p>
              )}
            </div>
          </li>
        ))}
      </ol>
      <ConnectionStatus connection={activity.connection} onReconnect={onReconnect} />
    </div>
  );
}

interface AnnouncerState {
  status: InvestigationStatus;
  connection: StreamConnection;
  /** Whether the connection was lost, stopped, or interrupted since it was last live. */
  interrupted: boolean;
  message: string;
}

const STATUS_ANNOUNCEMENTS: Partial<Record<InvestigationStatus, string>> = {
  running: "Investigation started.",
  completed: "Investigation completed.",
  failed: "Investigation failed.",
};

const CONNECTION_ANNOUNCEMENTS: Partial<Record<StreamConnection, string>> = {
  reconnecting: "Connection lost. Reconnecting.",
  stopped: "Live updates stopped.",
  interrupted: "Connection interrupted.",
};

/**
 * Returns the announcer state after a change of status or connection. Only transitions are
 * announced, never the state found when the page loads, and evidence is never announced, so a
 * replay after reconnecting announces at most the recovery and a changed status.
 */
function nextAnnouncement(
  previous: AnnouncerState,
  status: InvestigationStatus,
  connection: StreamConnection,
): AnnouncerState {
  const messages: string[] = [];
  let interrupted = previous.interrupted;
  if (connection !== previous.connection) {
    if (connection === "reconnecting" || connection === "stopped" || connection === "interrupted") {
      interrupted = true;
    }
    if (connection === "live" && interrupted) {
      interrupted = false;
      messages.push("Live updates reconnected.");
    }
    const lost = CONNECTION_ANNOUNCEMENTS[connection];
    if (lost) {
      messages.push(lost);
    }
  }
  const started = status !== previous.status ? STATUS_ANNOUNCEMENTS[status] : undefined;
  if (started) {
    messages.push(started);
  }
  return {
    status,
    connection,
    interrupted,
    // Keeps the last announcement when nothing new is announced, so it is not read again.
    message: messages.length > 0 ? messages.join(" ") : previous.message,
  };
}

/**
 * A visually hidden live region announcing the investigation's start, completion, or failure and
 * the recovery of a lost connection. Render it once per page, outside the activity panels, which
 * appear twice; it stays mounted so screen readers notice its changes. The timeline itself is not
 * a live region, so evidence is never announced.
 */
export function ActivityAnnouncer({
  status,
  connection,
}: {
  status: InvestigationStatus;
  connection: StreamConnection;
}) {
  const [state, setState] = useState<AnnouncerState>({
    status,
    connection,
    interrupted: false,
    message: "",
  });
  let current = state;
  if (status !== state.status || connection !== state.connection) {
    // Derived during rendering, as React recommends for state that follows props.
    current = nextAnnouncement(state, status, connection);
    setState(current);
  }
  return (
    <p role="status" aria-live="polite" aria-label="Investigation updates" className="sr-only">
      {current.message}
    </p>
  );
}

/** Marks the activity panel while a demonstration has interrupted its stream. */
const INTERRUPTED_PANEL = "ring-2 ring-inset ring-warning/60";

/** Right-hand activity column shown on large screens. */
export function ActivitySidePanel(props: ActivityPanelProps) {
  return (
    <aside
      aria-labelledby="activity-heading"
      data-tour="activity"
      className={cn(
        "hidden w-80 shrink-0 border-l border-border bg-sidebar/40 px-6 py-8 transition-shadow lg:block",
        props.activity.connection === "interrupted" && INTERRUPTED_PANEL,
      )}
    >
      <h2 id="activity-heading" className="mb-6 text-lg font-semibold">
        Activity
      </h2>
      <ActivityPanelContent {...props} />
    </aside>
  );
}

/** Expandable activity section that replaces the side panel on smaller screens. */
export function ActivityDisclosure(props: ActivityPanelProps) {
  return (
    <details
      data-tour="activity"
      className={cn(
        "mb-8 rounded-lg border border-border bg-panel transition-shadow lg:hidden",
        props.activity.connection === "interrupted" && INTERRUPTED_PANEL,
      )}
    >
      <summary className="cursor-pointer px-4 py-3 font-medium">Activity</summary>
      <div className="border-t border-border px-4 py-4">
        <ActivityPanelContent {...props} />
      </div>
    </details>
  );
}
