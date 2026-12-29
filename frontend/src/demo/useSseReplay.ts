import { useEffect, useEffectEvent, useState } from "react";
import {
  isTerminalStatus,
  type InvestigationActivity,
  type StreamResumption,
} from "../investigations/events";
import { isToolEvidence, type InvestigationStatus } from "../investigations/investigations";
import { ApiError } from "../lib/api";
import { delay, withRetries } from "./requests";
import { getStreamReplayProbe, replayOutcome, type ReplayOutcome } from "./sseReplay";

/** How often the API is asked whether evidence was stored while the stream is interrupted. */
export const PROBE_INTERVAL_MS = 2_000;

/**
 * How long the stream stays interrupted when no evidence is stored, before it resumes anyway and
 * reports that nothing was missed. Only a limit: the stream resumes as soon as evidence is stored.
 * Local inference can take a minute between tool calls.
 */
export const MAX_INTERRUPTION_MS = 120_000;

/**
 * What the API reported during an interruption: the evidence stored after the cursor, `null`
 * before the first answer; whether reading it again keeps failing (`stale`); and whether the
 * stream resumed because the investigation finished or the interruption lasted too long, with
 * nothing stored.
 */
export interface ProbeState {
  missed: number | null;
  stale: boolean;
  resumedWithout: "finished" | "time_limit" | null;
}

/**
 * How far the demonstration has got:
 *
 * - `waiting`: for the live stream of the unfinished investigation to receive a diagnostic tool's
 *   evidence.
 * - `finished`: the investigation ended before the stream could be interrupted.
 * - `interrupted`: the stream is closed while the API is asked whether evidence was stored.
 * - `resuming`: the stream was opened again and is replaying what it missed.
 * - `verified`: the resumed stream's replay was checked; see `ReplayOutcome`.
 * - `failed`: the API refused the probe (`unavailable`) or it kept failing (`error`); the stream
 *   was resumed.
 */
export type SseReplayProgress =
  | { stage: "waiting" }
  | { stage: "finished" }
  | { stage: "interrupted"; resumption: StreamResumption; probe: ProbeState }
  | { stage: "resuming"; resumption: StreamResumption; probe: ProbeState }
  | {
      stage: "verified";
      resumption: StreamResumption;
      probe: ProbeState;
      outcome: ReplayOutcome;
    }
  | { stage: "failed"; reason: "unavailable" | "error" };

const INITIAL_PROBE: ProbeState = { missed: null, stale: false, resumedWithout: null };

interface ProbeRun {
  investigationId: string;
  after: string;
  signal: AbortSignal;
  report: (probe: ProbeState) => void;
}

/** Asks the API until evidence was stored after the cursor, the investigation finished, or too long passed. */
async function waitForMissedEvidence(run: ProbeRun): Promise<void> {
  const started = Date.now();
  let missed: number | null = null;
  for (;;) {
    const probe = await withRetries(
      (signal) => getStreamReplayProbe(run.investigationId, run.after, signal),
      run.signal,
      () => run.report({ missed, stale: true, resumedWithout: null }),
    );
    missed = probe.evidence_after;
    if (missed > 0) {
      run.report({ missed, stale: false, resumedWithout: null });
      return;
    }
    if (isTerminalStatus(probe.investigation_status)) {
      run.report({ missed, stale: false, resumedWithout: "finished" });
      return;
    }
    if (Date.now() - started >= MAX_INTERRUPTION_MS) {
      console.warn("No evidence was stored during the stream interruption", run.investigationId);
      run.report({ missed, stale: false, resumedWithout: "time_limit" });
      return;
    }
    run.report({ missed, stale: false, resumedWithout: null });
    await delay(PROBE_INTERVAL_MS, run.signal);
  }
}

interface SseReplayOptions {
  investigationId: string;
  /** The most recent status known, from the stored investigation or its event stream. */
  status: InvestigationStatus;
  activity: InvestigationActivity;
  /** Closes the page's event stream; see `useInvestigationEvents`. */
  interrupt: () => void;
  /** Reopens the page's event stream after the evidence `after`. */
  resume: (after: string) => void;
}

/** Results of the current run, tagged with the interruption they belong to. */
interface Tagged<T> {
  seq: number;
  value: T;
}

/**
 * Runs the SSE Reconnection demonstration on the page's own event stream: once the stream of the
 * running investigation is live and has received a diagnostic tool's evidence, closes it, keeps it closed until the
 * API reports evidence stored after the last evidence received, then reopens it after that
 * evidence and checks what it replays.
 *
 * Nothing is assumed from elapsed time: the stream resumes when the API reports missed evidence,
 * and replay is reported only from the evidence IDs the resumed stream sent. Only this browser's
 * stream is affected; the investigation continues on the backend.
 *
 * Unmounting, for example when the tour is dismissed, stops every request and timer, and resumes
 * an interrupted stream, which then recovers what it missed. Results of an earlier run never
 * affect a later one.
 *
 * @returns The progress; whether the investigation has finished, so a retry needs a new one; and
 *   `retry`, which runs the demonstration again on this investigation while it is unfinished.
 */
export function useSseReplay({
  investigationId,
  status,
  activity,
  interrupt,
  resume,
}: SseReplayOptions) {
  // Interruptions up to this one belong to earlier runs, including those of a demonstration shown
  // before on this page, so showing it again starts a new run.
  const [retiredSeq, setRetiredSeq] = useState(() => activity.resumption?.seq ?? 0);
  const [probe, setProbe] = useState<Tagged<ProbeState> | null>(null);
  const [failure, setFailure] = useState<Tagged<"unavailable" | "error"> | null>(null);
  const onInterrupt = useEffectEvent(interrupt);
  const onResume = useEffectEvent(resume);

  const finished = isTerminalStatus(status) || activity.connection === "ended";
  const resumption =
    activity.resumption && activity.resumption.seq > retiredSeq ? activity.resumption : null;
  // The workflow's record that it verified the customer is not a diagnostic tool's evidence, so
  // the stream is interrupted only once a tool's evidence has arrived.
  const ready =
    resumption === null &&
    !finished &&
    activity.connection === "live" &&
    activity.evidence.some((item) => isToolEvidence(item.source));
  const interruptedSeq = resumption?.boundary === "interrupted" ? resumption.seq : null;
  const after = resumption?.after ?? null;

  useEffect(() => {
    if (ready) {
      onInterrupt();
    }
  }, [ready]);

  useEffect(() => {
    if (interruptedSeq === null || after === null) {
      return;
    }
    const seq = interruptedSeq;
    const controller = new AbortController();
    const { signal } = controller;
    let resumed = false;
    const resumeOnce = () => {
      resumed = true;
      onResume(after);
    };
    const report = (value: ProbeState) => {
      if (!signal.aborted) {
        setProbe({ seq, value });
      }
    };
    waitForMissedEvidence({ investigationId, after, signal, report }).then(
      () => {
        // A run stopped meanwhile resumes nothing: a later interruption may resume after the same evidence.
        if (!signal.aborted) {
          resumeOnce();
        }
      },
      (error) => {
        if (signal.aborted) {
          return;
        }
        // A 401 ends the session, which sends the engineer to the login page.
        if (!(error instanceof ApiError && error.status === 401)) {
          console.error("SSE replay demonstration failed", investigationId, error);
          const unavailable = error instanceof ApiError && [403, 404, 422].includes(error.status);
          setFailure({ seq, value: unavailable ? "unavailable" : "error" });
        }
        resumeOnce();
      },
    );
    return () => {
      controller.abort();
      // Leaving the demonstration restores the stream, which recovers what it missed.
      if (!resumed) {
        resumeOnce();
      }
    };
  }, [investigationId, interruptedSeq, after]);

  // Not while interrupted, when the run resumes the stream itself. A resumed stream still
  // connecting is fine: the next run interrupts it only once it is live.
  const retry = () => {
    if (!finished && activity.resumption?.boundary !== "interrupted") {
      setRetiredSeq(activity.resumption?.seq ?? 0);
    }
  };

  return {
    progress: sseReplayProgress(resumption, activity, finished, probe, failure),
    finished,
    retry,
  };
}

function sseReplayProgress(
  resumption: StreamResumption | null,
  activity: InvestigationActivity,
  finished: boolean,
  probe: Tagged<ProbeState> | null,
  failure: Tagged<"unavailable" | "error"> | null,
): SseReplayProgress {
  if (resumption === null) {
    return { stage: finished ? "finished" : "waiting" };
  }
  if (failure?.seq === resumption.seq) {
    return { stage: "failed", reason: failure.value };
  }
  const probed = probe?.seq === resumption.seq ? probe.value : INITIAL_PROBE;
  if (resumption.boundary === "interrupted") {
    return { stage: "interrupted", resumption, probe: probed };
  }
  if (resumption.boundary === "pending") {
    return { stage: "resuming", resumption, probe: probed };
  }
  // The evidence is checked once the boundary is known; later live evidence follows the replay.
  return {
    stage: "verified",
    resumption,
    probe: probed,
    outcome: replayOutcome(resumption, activity.evidence, probed.missed) ?? {
      kind: "stream_lost",
    },
  };
}
