import { useEffect, useState } from "react";
import { isTerminalStatus } from "../investigations/events";
import type { InvestigationStatus } from "../investigations/investigations";
import { ApiError } from "../lib/api";
import { useSession } from "../session/session";
import {
  delay,
  isTransient,
  MAX_ATTEMPTS,
  RETRY_DELAY_MS,
  withDeadline,
  withRetries,
} from "./requests";
import {
  getWorkerRecovery,
  isFinalPhase,
  requestWorkerInterruption,
  type RecoveryPhase,
  type WorkerRecovery,
} from "./workerRecovery";

/**
 * How far the demonstration has got. Only `tracking` reports the interruption and recovery, always
 * as last read from the API.
 *
 * - `checking`: reading whether an interruption was already requested.
 * - `waiting`: waiting for the verified processing point: the investigation running with an
 *   observed diagnostic tool result stored.
 * - `requesting`: asking the API to interrupt the worker.
 * - `tracking`: following the API's recovery phase. `stale` while reading it again keeps failing,
 *   so the phase shown is only the last one known. Polling stops at a final phase, or with
 *   `timedOut` when a phase lasts longer than expected; `retry` resumes it.
 * - `missed`: the investigation ended before an interruption was requested.
 * - `rejected`: the API kept refusing the interruption; `reason` is its explanation.
 * - `failed`: the demonstration is `unavailable` to this engineer, or an `error` stopped it.
 */
export type WorkerRecoveryProgress =
  | { stage: "checking" }
  | { stage: "waiting" }
  | { stage: "requesting" }
  | { stage: "tracking"; recovery: WorkerRecovery; timedOut: boolean; stale?: boolean }
  | { stage: "missed" }
  | { stage: "rejected"; reason: string }
  | { stage: "failed"; reason: "unavailable" | "error" };

/** How often the recovery phase is read while it can still change. */
export const POLL_INTERVAL_MS = 2_000;

/**
 * How long a phase may last before polling stops as timed out. Workers check for a request about
 * once a second; an interrupted job keeps its lease until it expires, up to 30 seconds, before
 * another attempt claims it. A reclaimed attempt runs the rest of the investigation, which can take
 * minutes with local inference, so it has no limit: it ends when the investigation does.
 */
export const PHASE_TIMEOUTS_MS: Partial<Record<RecoveryPhase, number>> = {
  requested: 30_000,
  interrupted: 90_000,
};

interface RecoveryRun {
  investigationId: string;
  csrfToken: string;
  /** Whether the investigation is at the verified processing point the API requires. */
  atProcessingPoint: boolean;
  /** Whether the investigation has ended. */
  finished: boolean;
  signal: AbortSignal;
  report: (progress: WorkerRecoveryProgress) => void;
}

function isConflict(error: unknown): error is ApiError {
  return error instanceof ApiError && error.status === 409;
}

function readRecovery(run: RecoveryRun, onRetry?: () => void): Promise<WorkerRecovery | null> {
  return withRetries(
    (signal) => getWorkerRecovery(run.investigationId, signal),
    run.signal,
    onRetry,
  );
}

/**
 * Requests the interruption, or returns `null` after reporting why the API kept refusing it.
 *
 * A failed, refused, or unanswered request may still have been stored, for example by this
 * request before its response was lost, or by another tab, so the stored state is read before
 * trying again. The API itself accepts at most one interruption per investigation.
 */
async function requestInterruption(run: RecoveryRun): Promise<WorkerRecovery | null> {
  for (let attempt = 1; ; attempt += 1) {
    let failure: unknown;
    try {
      return await withDeadline(
        (signal) => requestWorkerInterruption(run.investigationId, run.csrfToken, signal),
        run.signal,
      );
    } catch (error) {
      if (run.signal.aborted || !(isConflict(error) || isTransient(error))) {
        throw error;
      }
      failure = error;
    }
    const stored = await readRecovery(run);
    if (stored) {
      return stored;
    }
    if (attempt >= MAX_ATTEMPTS) {
      if (!isConflict(failure)) {
        throw failure;
      }
      const reason = typeof failure.detail === "string" ? failure.detail : "";
      console.warn("Worker interruption refused", run.investigationId, reason);
      run.report({ stage: "rejected", reason });
      return null;
    }
    // Refused, for example because no worker held the job's lease at that moment.
    await delay(RETRY_DELAY_MS, run.signal);
  }
}

/** Follows the recovery phase until it is final or lasts longer than expected. */
async function track(run: RecoveryRun, initial: WorkerRecovery): Promise<void> {
  let recovery = initial;
  let phaseSince = Date.now();
  for (;;) {
    const limit = PHASE_TIMEOUTS_MS[recovery.phase];
    const timedOut = limit !== undefined && Date.now() - phaseSince >= limit;
    run.report({ stage: "tracking", recovery, timedOut });
    if (isFinalPhase(recovery.phase) || timedOut) {
      if (timedOut) {
        console.warn("Worker recovery phase timed out", run.investigationId, recovery.phase);
      }
      return;
    }
    await delay(POLL_INTERVAL_MS, run.signal);
    const known = recovery;
    // While reads keep failing, the phase shown is only the last one known.
    const next = await readRecovery(run, () =>
      run.report({ stage: "tracking", recovery: known, timedOut: false, stale: true }),
    );
    if (!next) {
      // The interruption was stored, so the investigation is no longer accessible here.
      throw new ApiError(404, "The worker recovery demonstration is no longer available");
    }
    if (next.phase !== recovery.phase) {
      phaseSince = Date.now();
    }
    recovery = next;
  }
}

/**
 * Runs the demonstration from what the API has stored: follows an interruption already requested,
 * for example before a reload, or requests one once the investigation is at the processing point.
 */
async function runWorkerRecovery(run: RecoveryRun): Promise<void> {
  let recovery = await readRecovery(run);
  if (!recovery) {
    if (run.finished) {
      run.report({ stage: "missed" });
      return;
    }
    if (!run.atProcessingPoint) {
      run.report({ stage: "waiting" });
      return;
    }
    run.report({ stage: "requesting" });
    recovery = await requestInterruption(run);
    if (!recovery) {
      return;
    }
  }
  await track(run, recovery);
}

function failure(error: unknown): WorkerRecoveryProgress {
  const unavailable = error instanceof ApiError && (error.status === 403 || error.status === 404);
  return { stage: "failed", reason: unavailable ? "unavailable" : "error" };
}

interface WorkerRecoveryOptions {
  investigationId: string;
  /** The most recent status known, from the stored investigation or its event stream. */
  status: InvestigationStatus;
  /**
   * Whether the event stream has reported an observed result of a diagnostic tool. An older
   * workflow's customer verification and unavailable tools do not count, so the worker is
   * interrupted while it investigates.
   */
  observedToolResult: boolean;
}

/**
 * Runs the Worker Recovery demonstration for the demo operator's investigation: once it is running
 * with an observed diagnostic tool result, asks the API to interrupt its worker, then follows the
 * API's recovery phase.
 *
 * The API is the only source of the phase; nothing is assumed from elapsed time. Every run reads the
 * stored state before requesting an interruption, and again after a request fails, so reloads and
 * other tabs follow the same interruption instead of requesting another; the API enforces at most
 * one per investigation either way. Each request is abandoned after `REQUEST_TIMEOUT_MS`. The run starts again when the
 * investigation reaches the processing point or ends, and on `retry`. Unmounting stops every request
 * and timer; an interruption already requested still completes on the backend.
 *
 * @returns The progress; the last recovery state read from the API, kept when a later read fails
 *   or times out; and a function that runs the demonstration again from the stored state.
 */
export function useWorkerRecovery({
  investigationId,
  status,
  observedToolResult,
}: WorkerRecoveryOptions) {
  const { state } = useSession();
  const csrfToken = state.status === "authenticated" ? state.session.csrf_token : null;
  const atProcessingPoint = status === "running" && observedToolResult;
  const finished = isTerminalStatus(status);
  const [progress, setProgress] = useState<WorkerRecoveryProgress>({ stage: "checking" });
  const [recovery, setRecovery] = useState<WorkerRecovery | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (csrfToken === null) {
      return;
    }
    const controller = new AbortController();
    const { signal } = controller;
    const report = (next: WorkerRecoveryProgress) => {
      if (!signal.aborted) {
        setProgress(next);
        if (next.stage === "tracking") {
          setRecovery(next.recovery);
        }
      }
    };
    const run = { investigationId, csrfToken, atProcessingPoint, finished, signal, report };
    runWorkerRecovery(run).catch((error: unknown) => {
      // A 401 ends the session, which sends the engineer to the login page.
      if (signal.aborted || (error instanceof ApiError && error.status === 401)) {
        return;
      }
      console.error("Worker recovery demonstration failed", investigationId, error);
      report(failure(error));
    });
    return () => controller.abort();
  }, [investigationId, csrfToken, atProcessingPoint, finished, attempt]);

  const retry = () => {
    setProgress({ stage: "checking" });
    setAttempt((value) => value + 1);
  };
  return { progress, recovery, retry };
}
