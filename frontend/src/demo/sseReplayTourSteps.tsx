import type { ReactNode } from "react";
import { Link } from "react-router";
import { RECOVERED_LABEL } from "../components/ActivityPanel";
import type { TourStep } from "../components/GuidedTour";
import { DEMO_MODE_PATH } from "../components/layout/navigation";
import { Button } from "../components/ui/button";
import { buttonClasses } from "../components/ui/button-classes";
import type { StreamConnection } from "../investigations/events";
import type { InvestigationStatus } from "../investigations/investigations";
import { plural } from "./sseReplay";
import type { SseReplayProgress } from "./useSseReplay";

/** What the tour explains, and the ways to run the demonstration again. */
export interface SseReplayTourState {
  /** The most recent status known, from the stored investigation or its event stream. */
  status: InvestigationStatus;
  progress: SseReplayProgress;
  /** The page's stream connection now. */
  connection: StreamConnection;
  /** Whether the investigation has finished, so running again needs a new investigation. */
  finished: boolean;
  /** Interrupts the stream again on this unfinished investigation. */
  retry: () => void;
  /** Starts a new investigation of the prepared problem and opens it with this tour. */
  startNew: () => void;
  /** Whether a new investigation is being started. */
  starting: boolean;
  /** Why the last start of a new investigation failed, if it did. */
  launchError: string | null;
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

/** The way to run the demonstration again: on this investigation, or on a new one once it ended. */
function runAgain(state: SseReplayTourState): ReactNode {
  if (!state.finished) {
    return (
      <Button variant="secondary" onClick={state.retry}>
        Try again
      </Button>
    );
  }
  return (
    <Button variant="secondary" disabled={state.starting} onClick={state.startNew}>
      {state.starting ? "Starting…" : "Start a new investigation"}
    </Button>
  );
}

function introductionStep(): TourStep {
  return {
    id: "introduction",
    target: "activity",
    title: "SSE reconnection",
    content: paragraphs([
      "This demonstration follows a real investigation through a Server-Sent Events (SSE) stream.",
      "The demo deliberately disconnects the browser's event stream while the investigation continues running on the server.",
      "You'll see how the browser recovers missed evidence after reconnecting, without losing or duplicating events.",
      "Nothing is simulated.",
    ]),
    ready: true,
    waiting: null,
  };
}

function interruptionWaiting(status: InvestigationStatus): string {
  return status === "pending"
    ? "Waiting for a worker to start the investigation…"
    : "Waiting for the agent's first diagnostic tool evidence. The connection is interrupted once it arrives.";
}

function interruptionStep(state: SseReplayTourState): TourStep {
  const { progress } = state;
  const base = { id: "interruption", target: "activity", title: "Interrupting the connection" };
  switch (progress.stage) {
    case "waiting":
      return {
        ...base,
        content: null,
        ready: false,
        waiting: <p>{interruptionWaiting(state.status)}</p>,
      };
    case "finished":
      return {
        ...base,
        content: paragraphs([
          "The investigation finished before any diagnostic tool evidence arrived over a live connection, so there was nothing to interrupt.",
          "Start a new investigation to see the reconnection.",
          state.launchError,
        ]),
        ready: true,
        waiting: null,
        action: runAgain(state),
      };
    case "failed":
      return {
        ...base,
        content: <p>The demonstration stopped; see the next step.</p>,
        ready: true,
        waiting: null,
      };
    default:
      return {
        ...base,
        content: paragraphs([
          "After receiving the first diagnostic tool result, the demo disconnects this browser's event stream.",
          "Previously received evidence remains visible in Activity, while the investigation continues running on the server.",
          "The demo periodically checks the API for new evidence while the stream is disconnected.",
        ]),
        ready: true,
        waiting: null,
      };
  }
}

/** What the page's stream is doing now, so the tour never claims a connection it lacks. */
function connectionNow(connection: StreamConnection): string | null {
  switch (connection) {
    case "live":
      return "The live connection is restored, and new evidence keeps arriving as it is stored.";
    case "ended":
      return "The investigation has since finished.";
    case "connecting":
    case "reconnecting":
      return "The connection is not live; the browser is reconnecting on its own.";
    case "stopped":
      return "Live updates have stopped; reconnect from Activity to follow the investigation.";
    default:
      return null;
  }
}

function recoveryContent(
  progress: Extract<SseReplayProgress, { stage: "verified" }>,
): (string | null)[] {
  const { outcome } = progress;
  switch (outcome.kind) {
    case "recovered":
      return [
        "The browser reconnected using the ID of the last event it received. The server replayed the evidence missed during the disconnection.",
        `Recovered evidence is marked “${RECOVERED_LABEL}” in Activity. Each recovered event appears exactly once, in its original order.`,
      ];
    case "nothing_missed":
      return [
        "The browser reconnected, but no evidence was stored while it was disconnected, so nothing was missed.",
        "Recovery of missed evidence was not demonstrated this time.",
      ];
    case "incomplete":
      return [
        outcome.confirmed === 0
          ? "The browser reconnected and received evidence that the server had not yet confirmed as missed, so recovery was not verified."
          : `The server confirmed ${plural(outcome.confirmed, "missed evidence event")}, but the browser received ${outcome.replayed} after reconnecting, so recovery was not verified.`,
      ];
    case "not_cursor_replay":
      return [
        "The browser reconnected, but the stream resent evidence it had already received, so the server did not resume after the last event ID.",
        "This page still shows each evidence once, but recovery of only the missed evidence was not demonstrated.",
      ];
    case "stream_lost":
      return [
        "The connection was lost again before the missed evidence was received, so recovery cannot be verified.",
      ];
  }
}

const REPLAY_WAITING: Record<"waiting" | "interrupted" | "resuming", string> = {
  // After Try again, until the next diagnostic tool evidence interrupts the connection again.
  waiting: "Waiting for the next diagnostic tool evidence to interrupt the connection again…",
  interrupted: "Waiting until the server has stored evidence this browser has not received…",
  resuming: "Reconnecting and receiving the missed evidence…",
};

function replayStep(state: SseReplayTourState): TourStep {
  const { progress } = state;
  const back = (
    <Link to={DEMO_MODE_PATH} className={buttonClasses("secondary")}>
      Back to Demo mode
    </Link>
  );
  const base = { id: "replay", target: "activity", title: "Recovering missed evidence" };
  if (progress.stage === "verified") {
    const verified = progress.outcome.kind === "recovered";
    return {
      ...base,
      content: paragraphs([
        ...recoveryContent(progress),
        connectionNow(state.connection),
        state.launchError,
      ]),
      ready: true,
      waiting: null,
      action: verified ? back : runAgain(state),
    };
  }
  if (progress.stage === "failed") {
    const unavailable = progress.reason === "unavailable";
    return {
      ...base,
      content: paragraphs([
        unavailable
          ? "This demonstration is not available for this investigation. It works only for investigations you started, while Demo Mode is available to you."
          : "The server could not be asked about new evidence.",
        connectionNow(state.connection),
        state.launchError,
      ]),
      ready: true,
      waiting: null,
      action: unavailable ? back : runAgain(state),
    };
  }
  if (progress.stage === "finished") {
    return {
      ...base,
      content: <p>This step was not reached.</p>,
      ready: true,
      waiting: null,
      action: back,
    };
  }
  return {
    ...base,
    content: null,
    ready: false,
    waiting: <p>{REPLAY_WAITING[progress.stage]}</p>,
  };
}

/**
 * Returns the three steps of the SSE Reconnection tour: an introduction, the interruption, and the
 * recovery of the missed evidence. Each is ready once what it explains has happened, or once the demonstration stopped
 * before it. Moving between steps never changes the connection.
 */
export function sseReplayTourSteps(state: SseReplayTourState): TourStep[] {
  return [introductionStep(), interruptionStep(state), replayStep(state)];
}
