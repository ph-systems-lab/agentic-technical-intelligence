import type { ReactNode } from "react";
import { Link } from "react-router";
import type { TourStep } from "../components/GuidedTour";
import { DEMO_MODE_PATH } from "../components/layout/navigation";
import { buttonClasses } from "../components/ui/button-classes";
import {
  isTerminalStatus,
  type InvestigationActivity,
  type StreamConnection,
} from "../investigations/events";
import {
  evidenceSourceLabel,
  isCustomerVerification,
  type Diagnosis,
  type EvidenceReference,
  type InvestigationStatus,
} from "../investigations/investigations";

/** What the tour explains: the investigation's current, actual state. */
export interface AiInvestigationTourState {
  /** The most recent status known, from the stored investigation or its event stream. */
  status: InvestigationStatus;
  activity: InvestigationActivity;
  /** The stored diagnosis, once the investigation completed and was loaded again. */
  diagnosis: Diagnosis | null;
  /** Whether the investigation completed but its diagnosis has not been loaded yet. */
  diagnosisLoading: boolean;
}

const CONNECTION_NOTES: Partial<Record<StreamConnection, string>> = {
  connecting: "Connecting to live updates…",
  reconnecting:
    "The live connection was interrupted. The page is reconnecting and will receive any evidence it missed.",
  stopped: "Live updates stopped. Use Reconnect in Activity to resume them.",
};

/** Renders each non-empty text as a paragraph. */
function paragraphs(texts: (string | null)[]): ReactNode {
  return (
    <div className="flex flex-col gap-2">
      {texts.filter(Boolean).map((text) => (
        <p key={text}>{text}</p>
      ))}
    </div>
  );
}

function plural(count: number, noun: string): string {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

const ACTIVITY_TEXT: Record<InvestigationStatus, string> = {
  pending:
    "The investigation is queued. A worker process claims it from the job queue, and this timeline follows it live.",
  running:
    "A worker is running the investigation now. This timeline updates live from the server as the agent works.",
  completed:
    "The investigation has finished. This timeline shows what the worker recorded, from queueing to completion.",
  failed:
    "The investigation failed. This timeline shows how far it got before it stopped; nothing here was prepared in advance.",
};

function activityStep({ status, activity }: AiInvestigationTourState): TourStep {
  return {
    id: "activity",
    target: "activity",
    title: "A real investigation",
    content: paragraphs([ACTIVITY_TEXT[status], CONNECTION_NOTES[activity.connection] ?? null]),
    ready: true,
    waiting: null,
  };
}

/** The evidence of diagnostic tools, without an older workflow's customer verification. */
function diagnosticEvidence(activity: InvestigationActivity): EvidenceReference[] {
  return activity.evidence.filter((item) => !isCustomerVerification(item.source));
}

function evidenceSummary(evidence: EvidenceReference[], running: boolean): string {
  const sources = [...new Set(evidence.map((item) => evidenceSourceLabel(item.source)))];
  const unavailable = evidence.filter((item) => item.outcome === "unavailable").length;
  return [
    `So far, ${plural(evidence.length, "piece")} of evidence ${evidence.length === 1 ? "was" : "were"} stored from: ${sources.join(", ")}.`,
    unavailable > 0
      ? `${plural(unavailable, "source")} ${unavailable === 1 ? "was" : "were"} unavailable; that is recorded as a limitation, not a finding.`
      : "",
    running ? "More may arrive while the agent works." : "",
  ]
    .filter(Boolean)
    .join(" ");
}

const EVIDENCE_WAITING_TEXT: Record<InvestigationStatus, string> = {
  pending:
    "Waiting for a worker to start the investigation. Evidence appears in Activity as the agent stores it.",
  running: "The agent is working. Evidence appears in Activity as soon as it is stored.",
  // A finished investigation's evidence arrives once the event stream has replayed it.
  completed: "Receiving the evidence that was collected…",
  failed: "Receiving the evidence that was collected…",
};

function evidenceStep({ status, activity }: AiInvestigationTourState): TourStep {
  const finished = isTerminalStatus(status) && activity.connection === "ended";
  const note = CONNECTION_NOTES[activity.connection] ?? null;
  const evidence = diagnosticEvidence(activity);
  let content: ReactNode = null;
  if (evidence.length > 0) {
    content = paragraphs([
      "The agent decides which diagnostic tools to call. Each call goes through a purpose-specific tool that checks access to this customer, and its result is stored as evidence.",
      evidenceSummary(evidence, status === "running"),
      note,
    ]);
  } else if (finished) {
    content = (
      <p>
        {status === "failed"
          ? "The investigation stopped before storing any diagnostic evidence."
          : "The investigation completed without storing any diagnostic evidence."}
      </p>
    );
  }
  return {
    id: "evidence",
    target: "activity-evidence",
    title: "Evidence collection",
    content,
    ready: content !== null,
    waiting: paragraphs([EVIDENCE_WAITING_TEXT[status], note]),
  };
}

function diagnosisContent(status: InvestigationStatus, diagnosis: Diagnosis | null): ReactNode {
  if (diagnosis) {
    const { limitations, root_cause: rootCause, escalation } = diagnosis;
    return paragraphs([
      "Check the supporting evidence to assess whether the diagnosis is justified.",
      rootCause
        ? null
        : "The evidence did not establish a root cause. An inconclusive result is a valid outcome, not a failure.",
      `Confidence: ${diagnosis.confidence_label}. Confidence is a category reflecting the evidence, not a probability.`,
      limitations.length === 0
        ? "No limitations were reported."
        : `${plural(limitations.length, "limitation")} ${limitations.length === 1 ? "explains" : "explain"} what the evidence could not establish.`,
      escalation.recommended
        ? "Escalation is recommended; the diagnosis explains why the case needs further review."
        : null,
    ]);
  }
  return (
    <p>
      {status === "failed"
        ? "The investigation failed before producing a diagnosis, so there is no outcome, confidence, or limitations to review."
        : "The investigation completed without a stored diagnosis, so there is no outcome or confidence to review."}
    </p>
  );
}

function diagnosisStep(state: AiInvestigationTourState): TourStep {
  const { status, activity, diagnosis, diagnosisLoading } = state;
  const ready = status === "failed" || (status === "completed" && !diagnosisLoading);
  return {
    id: "diagnosis",
    target: "diagnosis",
    title: "Diagnosis, confidence, and limitations",
    content: ready ? diagnosisContent(status, diagnosis) : null,
    ready,
    waiting: paragraphs([
      status === "completed"
        ? "Loading the diagnosis…"
        : "The diagnosis, its confidence, and its limitations appear on the Overview tab when the investigation completes.",
      CONNECTION_NOTES[activity.connection] ?? null,
    ]),
  };
}

function findingsStep(state: AiInvestigationTourState): TourStep {
  const { status, activity, diagnosis, diagnosisLoading } = state;
  const ready = status === "failed" || (status === "completed" && !diagnosisLoading);
  return {
    id: "findings-evidence",
    target: "findings-evidence-tab",
    title:
      status === "failed" ? "Inspect collected evidence" : "Inspect and challenge the conclusions",
    content: (
      <p>
        {diagnosis
          ? "Open Findings & Evidence to check each finding and hypothesis against the evidence it cites, and to review all evidence collected. Challenge any conclusion the evidence does not support before acting on it."
          : "There are no findings to inspect. Findings & Evidence still lists any evidence that was collected."}
      </p>
    ),
    ready,
    waiting: paragraphs([
      "Findings appear on Findings & Evidence when the investigation completes.",
      CONNECTION_NOTES[activity.connection] ?? null,
    ]),
    action: (
      <Link to={DEMO_MODE_PATH} className={buttonClasses("secondary")}>
        Back to Demo mode
      </Link>
    ),
  };
}

/**
 * Returns the four steps of the AI investigation tour for the investigation's current state. Each
 * step describes only what the page actually shows and waits until it exists.
 */
export function aiInvestigationTourSteps(state: AiInvestigationTourState): TourStep[] {
  return [activityStep(state), evidenceStep(state), diagnosisStep(state), findingsStep(state)];
}
