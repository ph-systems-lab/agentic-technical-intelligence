import type { ReactNode } from "react";
import { Link } from "react-router";
import type { TourStep } from "../components/GuidedTour";
import { DEMO_MODE_PATH } from "../components/layout/navigation";
import { Button } from "../components/ui/button";
import { buttonClasses } from "../components/ui/button-classes";
import type { InvestigationStatus } from "../investigations/investigations";
import type { WorkerRecoveryProgress } from "./useWorkerRecovery";
import type { RecoveryPhase, WorkerRecovery } from "./workerRecovery";

/** What the tour explains: the investigation and the recovery, as last reported by the API. */
export interface WorkerRecoveryTourState {
  /** The most recent status known, from the stored investigation or its event stream. */
  status: InvestigationStatus;
  /** Whether the event stream has reported an observed result of a diagnostic tool. */
  observedToolResult: boolean;
  progress: WorkerRecoveryProgress;
  /** The last recovery state read from the API, if any. */
  recovery: WorkerRecovery | null;
  /** Runs the demonstration again from the stored state; only ever offered as an explicit button. */
  retry: () => void;
}

/**
 * How far the API has confirmed the recovery: 0 nothing yet, 1 the worker acknowledged the
 * interruption, 2 a later attempt reclaimed the job, 3 that attempt finished the investigation.
 */
const CONFIRMED_LEVELS: Record<RecoveryPhase, number> = {
  requested: 0,
  not_interrupted: 0,
  interrupted: 1,
  reclaimed: 2,
  recovered: 3,
  recovery_failed: 3,
};

/** Why the demonstration cannot continue on its own, shown in the first step not yet confirmed. */
interface Issue {
  message: string;
  action?: ReactNode;
}

const timeFormat = new Intl.DateTimeFormat(undefined, { timeStyle: "medium" });

/** Formats a timestamp from the API as a time of day, or `null` if it cannot be parsed. */
function formatTime(value: string | null): string | null {
  const date = value ? new Date(value) : null;
  return date && !Number.isNaN(date.getTime()) ? timeFormat.format(date) : null;
}

function paragraphs(texts: (string | null)[]): ReactNode {
  return (
    <div className="flex flex-col gap-2">
      {texts.filter(Boolean).map((text) => (
        <p key={text}>{text}</p>
      ))}
    </div>
  );
}

function retryButton(label: string, onClick: () => void): ReactNode {
  return (
    <Button variant="secondary" onClick={onClick}>
      {label}
    </Button>
  );
}

function trackingIssue(
  progress: Extract<WorkerRecoveryProgress, { stage: "tracking" }>,
  retry: () => void,
): Issue | null {
  const { recovery, timedOut } = progress;
  if (recovery.phase === "not_interrupted") {
    return {
      message:
        "The worker was not interrupted: the attempt finished or was taken over before it acknowledged the request, so there is no recovery to show.",
    };
  }
  if (!timedOut) {
    return null;
  }
  const checkAgain = retryButton("Check again", retry);
  if (recovery.phase === "requested") {
    return {
      message:
        "The worker has not acknowledged the interruption. Workers honor interruption requests only when they run with Demo Mode enabled; check the worker's configuration.",
      action: checkAgain,
    };
  }
  return {
    message: "No worker has reclaimed the job yet. It is claimed once a worker is available.",
    action: checkAgain,
  };
}

function currentIssue({ progress, retry }: WorkerRecoveryTourState): Issue | null {
  switch (progress.stage) {
    case "missed":
      return {
        message:
          "The investigation ended before the worker could be interrupted, so there is no recovery to show. Run the demonstration again to try once more.",
      };
    case "rejected":
      return {
        message: `The API refused to interrupt the worker${progress.reason ? `: ${progress.reason}` : "."}`,
        action: retryButton("Try again", retry),
      };
    case "failed":
      return progress.reason === "unavailable"
        ? {
            message:
              "Worker recovery is not available for this investigation. It works only for investigations you started, while Demo Mode is available to you.",
          }
        : {
            message: "The recovery status could not be read. Check again in a moment.",
            action: retryButton("Check again", retry),
          };
    case "tracking":
      return trackingIssue(progress, retry);
    default:
      return null;
  }
}

const NOT_REACHED = "This step has not been reached.";

interface StepFacts {
  level: number;
  issue: Issue | null;
  /** The confirmation level the step explains. */
  stepLevel: number;
}

/**
 * Returns the step's content and readiness: what the API confirmed, the issue if it stopped the
 * demonstration at this step, or a note that a step after it was not reached.
 */
function outcome(
  { level, issue, stepLevel }: StepFacts,
  confirmed: () => ReactNode,
): Pick<TourStep, "content" | "ready" | "action"> {
  if (level >= stepLevel) {
    return { content: confirmed(), ready: true };
  }
  if (!issue) {
    return { content: null, ready: false };
  }
  if (level === stepLevel - 1) {
    return { content: <p>{issue.message}</p>, ready: true, action: issue.action };
  }
  return { content: <p>{NOT_REACHED}</p>, ready: true };
}

function introductionStep(): TourStep {
  return {
    id: "introduction",
    target: "activity",
    title: "Worker recovery",
    content: paragraphs([
      "This is a real investigation, run by a real worker.",
      "The demo interrupts this investigation's worker after evidence is collected. When the job's lease expires, the queue automatically retries it, resuming from the saved checkpoint without starting from scratch.",
      "Follow the recovery in real time. Nothing is simulated.",
    ]),
    ready: true,
    waiting: null,
  };
}

function interruptionWaiting({
  status,
  observedToolResult,
  progress,
}: WorkerRecoveryTourState): string {
  switch (progress.stage) {
    case "requesting":
      return "Asking the worker to stop…";
    case "tracking":
      return "Waiting for the worker to acknowledge the interruption…";
    case "waiting":
      if (status === "pending") {
        return "Waiting for a worker to start the investigation…";
      }
      return !observedToolResult
        ? "Waiting for the agent's first diagnostic tool result. The worker is interrupted once it is stored."
        : "Waiting for the worker to reach a point where it can be interrupted…";
    default:
      return "Checking the demonstration's status…";
  }
}

function interruptionStep(state: WorkerRecoveryTourState, facts: StepFacts): TourStep {
  const { recovery } = state;
  const acknowledgedAt = formatTime(recovery?.interrupted_at ?? null);
  return {
    id: "interruption",
    target: "activity-evidence",
    title: "Interrupting the worker",
    ...outcome(facts, () =>
      paragraphs([
        `The worker acknowledged the interruption of attempt ${recovery?.interrupted_attempt}${acknowledgedAt ? ` at ${acknowledgedAt}` : ""}.`,
        "The attempt then stops cooperatively, before its next step or by abandoning its current model or tool call. By design, an interrupted attempt can never complete the job.",
        "Only this attempt is interrupted; the worker process keeps running other jobs.",
      ]),
    ),
    waiting: <p>{interruptionWaiting(state)}</p>,
  };
}

function reclaimWaiting(recovery: WorkerRecovery | null): string {
  const expires = recovery?.phase === "interrupted" ? formatTime(recovery.lease_expires_at) : null;
  return [
    "Waiting for the job's lease to expire, so that another attempt can claim the job from the queue.",
    expires ? `The lease expires at ${expires}.` : "",
  ]
    .filter(Boolean)
    .join(" ");
}

function reclaimStep(state: WorkerRecoveryTourState, facts: StepFacts): TourStep {
  const { recovery } = state;
  return {
    id: "reclaim",
    target: "activity",
    title: "Reclaiming the job",
    ...outcome(facts, () =>
      paragraphs([
        `Attempt ${recovery?.current_attempt} claimed the job after the lease expired. New evidence from this attempt appears in Activity.`,
        "By design, a reclaimed attempt resumes from the investigation's last stored checkpoint, so evidence stored before the interruption is kept rather than collected again.",
        recovery?.phase === "reclaimed"
          ? "Recovery is not proven until this attempt finishes the investigation."
          : null,
      ]),
    ),
    waiting: <p>{reclaimWaiting(recovery)}</p>,
  };
}

function resultContent(recovery: WorkerRecovery | null): ReactNode {
  if (recovery?.phase === "recovered") {
    return paragraphs([
      `Attempt ${recovery.current_attempt} completed the investigation after attempt ${recovery.interrupted_attempt} was interrupted.`,
      "The diagnosis on the Overview tab comes from the recovered investigation.",
    ]);
  }
  return paragraphs([
    `Attempt ${recovery?.current_attempt} took over the job, but the investigation failed, so it did not recover successfully.`,
    "Activity shows how far it got.",
  ]);
}

function resultStep(state: WorkerRecoveryTourState, facts: StepFacts): TourStep {
  const { recovery } = state;
  const step = outcome(facts, () => resultContent(recovery));
  return {
    id: "result",
    target: "diagnosis",
    title: "Recovery outcome",
    ...step,
    waiting: (
      <p>
        {facts.level >= 2
          ? `Waiting for attempt ${recovery?.current_attempt} to finish the investigation…`
          : "The outcome appears once a later attempt finishes the investigation."}
      </p>
    ),
    // The issue's action, such as Check again, takes the place of the way back.
    action: step.action ?? (
      <Link to={DEMO_MODE_PATH} className={buttonClasses("secondary")}>
        Back to Demo mode
      </Link>
    ),
  };
}

/**
 * Returns the four steps of the Worker Recovery tour: an introduction, then the worker's
 * acknowledgment of the interruption, the job's reclaim by a later attempt, and the outcome. Each
 * of the last three is ready only once the API confirms it, or once the demonstration stopped
 * before it, which the step then explains. Moving between steps never changes the recovery.
 */
export function workerRecoveryTourSteps(state: WorkerRecoveryTourState): TourStep[] {
  const level = state.recovery ? CONFIRMED_LEVELS[state.recovery.phase] : 0;
  const issue = currentIssue(state);
  return [
    introductionStep(),
    interruptionStep(state, { level, issue, stepLevel: 1 }),
    reclaimStep(state, { level, issue, stepLevel: 2 }),
    resultStep(state, { level, issue, stepLevel: 3 }),
  ];
}
