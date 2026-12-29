import type { InvestigationStatus } from "../investigations/investigations";
import { ApiError, apiRequest } from "../lib/api";

/**
 * Where a Worker Recovery demonstration's interruption and recovery stand, derived by the API only
 * from persisted job and investigation state:
 *
 * - `requested`: stored; the attempt it applies to is still running and has not stopped yet.
 * - `not_interrupted` (final): that attempt ended first, because the job finished or was reclaimed.
 * - `interrupted`: the worker recorded the interruption and stopped; the job keeps its lease until
 *   it expires.
 * - `reclaimed`: a later attempt claimed the job and is running; recovery is not proven yet.
 * - `recovered` (final): a later attempt completed the investigation.
 * - `recovery_failed` (final): a later attempt failed the investigation.
 */
export type RecoveryPhase =
  "requested" | "not_interrupted" | "interrupted" | "reclaimed" | "recovered" | "recovery_failed";

const RECOVERY_PHASES: readonly RecoveryPhase[] = [
  "requested",
  "not_interrupted",
  "interrupted",
  "reclaimed",
  "recovered",
  "recovery_failed",
];

const FINAL_PHASES: readonly RecoveryPhase[] = ["not_interrupted", "recovered", "recovery_failed"];

/** Whether the phase can no longer change. */
export function isFinalPhase(phase: RecoveryPhase): boolean {
  return FINAL_PHASES.includes(phase);
}

/** The persisted state of a Worker Recovery demonstration, as returned by the API. */
export interface WorkerRecovery {
  investigation_id: string;
  investigation_status: InvestigationStatus;
  phase: RecoveryPhase;
  requested_at: string;
  requested_attempt: number;
  interrupted_at: string | null;
  interrupted_attempt: number | null;
  current_attempt: number;
  lease_expires_at: string | null;
  /** When the browser received this state; added by the browser, not part of the API's body. */
  received?: ReceivedAt;
}

/**
 * When the browser received a response: the server's clock, from the response's standard `Date`
 * header (whole seconds), and the browser's monotonic clock. Together they let the browser measure
 * time against the server's clock without trusting its own wall clock.
 */
export interface ReceivedAt {
  /** The server's time in milliseconds since the epoch, or `null` without a valid `Date` header. */
  serverTime: number | null;
  /** `performance.now()` when the response arrived. */
  monotonic: number;
}

/**
 * The API's detail for an investigation with no interruption requested. Its other `404`s mean the
 * investigation is not the operator's, or Demo Mode is disabled, and must never lead to a request.
 */
const NO_INTERRUPTION_DETAIL = "No interruption was requested.";

function workerRecoveryPath(id: string): string {
  return `/demo/worker-recovery/${encodeURIComponent(id)}`;
}

/** Rejects a response with a phase this browser does not know, rather than misreporting it. */
function checked(recovery: WorkerRecovery, received: ReceivedAt | undefined): WorkerRecovery {
  if (!RECOVERY_PHASES.includes(recovery.phase)) {
    throw new Error(`Unknown worker recovery phase: ${String(recovery.phase)}`);
  }
  return { ...recovery, received };
}

/** Reads a response's receipt time; see `ReceivedAt`. */
function receipt(response: Response): ReceivedAt {
  const date = Date.parse(response.headers.get("Date") ?? "");
  return { serverTime: Number.isNaN(date) ? null : date, monotonic: performance.now() };
}

/**
 * Loads the state of an investigation's interruption and recovery.
 *
 * @param id The investigation's UUID.
 * @param signal Aborts the request.
 * @returns The state, or `null` when the API reports that no interruption was requested.
 * @throws {ApiError} When the API refuses the request for another reason, including a `404` for an
 *   investigation that is not the operator's or while Demo Mode is disabled.
 */
export async function getWorkerRecovery(
  id: string,
  signal?: AbortSignal,
): Promise<WorkerRecovery | null> {
  let received: ReceivedAt | undefined;
  try {
    const recovery = await apiRequest<WorkerRecovery>(workerRecoveryPath(id), {
      signal,
      onResponse: (response) => (received = receipt(response)),
    });
    return checked(recovery, received);
  } catch (error) {
    if (
      error instanceof ApiError &&
      error.status === 404 &&
      error.detail === NO_INTERRUPTION_DETAIL
    ) {
      return null;
    }
    throw error;
  }
}

/**
 * Asks the API to interrupt the worker executing the demo operator's investigation. The API stores
 * only the request; the worker stops on its own, and the job is recovered through lease expiry.
 *
 * @param id The investigation's UUID.
 * @param csrfToken The session's CSRF token.
 * @param signal Aborts the request; the interruption may be stored anyway.
 * @throws {ApiError} With status `409` when the investigation cannot be interrupted now, and `404`
 *   when it is not the operator's or not accessible.
 */
export async function requestWorkerInterruption(
  id: string,
  csrfToken: string,
  signal?: AbortSignal,
): Promise<WorkerRecovery> {
  let received: ReceivedAt | undefined;
  const recovery = await apiRequest<WorkerRecovery>(`${workerRecoveryPath(id)}/interruption`, {
    method: "POST",
    csrfToken,
    signal,
    onResponse: (response) => (received = receipt(response)),
  });
  return checked(recovery, received);
}
