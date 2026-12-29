import { isInvestigationStatus, type InvestigationStatus } from "../investigations/investigations";
import { API_BASE_URL, notifyUnauthorized } from "../lib/api";
import { RequestTimeoutError, withDeadline } from "./requests";
import { CUSTOMER_ISOLATION_INVESTIGATIONS } from "./scenarios";

/**
 * The Customer Isolation demonstration's two requests: the same signed-in engineer asks the
 * ordinary investigation API for a prepared investigation of a customer assigned to them, and for
 * one of a customer that is not. Nothing here grants or checks access; the API decides.
 *
 * The restricted request is an ordinary `GET`, so the browser may receive a response body over the
 * network. The page never reads, parses, or displays it, whatever the status: only the status is
 * used, and the body is then cancelled, best effort.
 */

/** The status the API must answer the authorized request with. */
export const AUTHORIZED_EXPECTED_STATUS = 200;

/**
 * The status the API must answer the restricted request with. The API answers `404`, not `403`,
 * so that the response does not reveal whether the investigation exists. A `404` is therefore also
 * the answer when the prepared investigation is missing, which this page cannot tell apart.
 */
export const RESTRICTED_EXPECTED_STATUS = 404;

/**
 * How a request turned out:
 * - `expected`: the expected status, and for the authorized request the requested investigation.
 * - `invalid`: authorized only; the expected status, but not the requested investigation.
 * - `not-denied`: restricted only; a success (`2xx`) status instead of a denial.
 * - `body-timeout`: authorized only; the status arrived, but the body did not arrive in time.
 * - `unexpected`: any other status, which shows nothing either way.
 * - `no-response`: the API could not be reached or did not answer in time.
 */
export type IsolationOutcome =
  "expected" | "invalid" | "not-denied" | "body-timeout" | "unexpected" | "no-response";

export interface IsolationResult {
  outcome: IsolationOutcome;
  /** The HTTP status the API answered with, or `null` without a response. */
  status: number | null;
}

export interface AuthorizedResult extends IsolationResult {
  /** The returned investigation's status, when the requested investigation was returned. */
  investigationStatus?: InvestigationStatus;
}

export interface CustomerIsolationResults {
  authorized: AuthorizedResult;
  restricted: IsolationResult;
}

/**
 * The demonstration's conclusion: `observed` only when both requests had their expected outcome,
 * `not-denied` whenever the restricted request succeeded, and `inconclusive` otherwise.
 */
export type IsolationVerdict = "observed" | "not-denied" | "inconclusive";

const NO_RESPONSE: IsolationResult = { outcome: "no-response", status: null };

function fetchInvestigation(id: string, signal: AbortSignal): Promise<Response> {
  return fetch(`${API_BASE_URL}/investigations/${encodeURIComponent(id)}`, {
    headers: { Accept: "application/json" },
    credentials: "same-origin",
    cache: "no-store",
    signal,
  });
}

/**
 * Releases a response's body without reading it. Cancellation is best effort: its failures are
 * ignored, so they can never change the outcome recorded from the status.
 */
function discard(response: Response): void {
  try {
    response.body?.cancel().catch(() => {});
  } catch {
    // A body that is already locked or consumed needs no release.
  }
}

/** Records the status of a response as soon as it arrives, before its body is read. */
type StatusReceived = (status: number) => void;

/**
 * Sends a request and reads its outcome within one deadline, also abandoned as soon as `signal`
 * aborts; aborting `signal` rejects. A deadline reached before the status arrived is `no-response`;
 * one reached while the body was still arriving is `body-timeout`, with the received status.
 */
async function send<T extends IsolationResult>(
  request: (signal: AbortSignal, received: StatusReceived) => Promise<T>,
  signal: AbortSignal,
): Promise<T | IsolationResult> {
  signal.throwIfAborted();
  let receivedStatus: number | null = null;
  try {
    const result = await withDeadline(
      (requestSignal) => request(requestSignal, (status) => (receivedStatus = status)),
      signal,
    );
    signal.throwIfAborted();
    if (result.status === 401) {
      notifyUnauthorized();
    }
    return result;
  } catch (error) {
    if (signal.aborted) {
      throw error;
    }
    if (error instanceof RequestTimeoutError && receivedStatus !== null) {
      return { outcome: "body-timeout", status: receivedStatus };
    }
    return NO_RESPONSE;
  }
}

/** Requests the authorized investigation and reads its body, within the request's `signal`. */
async function requestAuthorized(
  signal: AbortSignal,
  received: StatusReceived,
): Promise<AuthorizedResult> {
  const response = await fetchInvestigation(
    CUSTOMER_ISOLATION_INVESTIGATIONS.authorized.id,
    signal,
  );
  const { status } = response;
  received(status);
  if (status !== AUTHORIZED_EXPECTED_STATUS) {
    discard(response);
    return { outcome: "unexpected", status };
  }
  let body: unknown;
  try {
    body = await response.json();
  } catch {
    // A deadline or navigation that stopped the read is not an invalid response.
    signal.throwIfAborted();
    // Only a fixed message and the status: the error or body could contain response content.
    console.warn(`The authorized response could not be parsed as JSON (HTTP ${status}).`);
    return { outcome: "invalid", status };
  }
  const { id, status: investigationStatus } = (body ?? {}) as { id?: unknown; status?: unknown };
  // Only the requested investigation counts as access to it.
  if (id !== CUSTOMER_ISOLATION_INVESTIGATIONS.authorized.id) {
    return { outcome: "invalid", status };
  }
  return {
    outcome: "expected",
    status,
    investigationStatus:
      typeof investigationStatus === "string" && isInvestigationStatus(investigationStatus)
        ? investigationStatus
        : undefined,
  };
}

/** Requests the restricted investigation and classifies it by status alone; the body is never read. */
async function requestRestricted(signal: AbortSignal): Promise<IsolationResult> {
  const response = await fetchInvestigation(
    CUSTOMER_ISOLATION_INVESTIGATIONS.restricted.id,
    signal,
  );
  const { status } = response;
  discard(response);
  if (status === RESTRICTED_EXPECTED_STATUS) {
    return { outcome: "expected", status };
  }
  if (status >= 200 && status < 300) {
    return { outcome: "not-denied", status };
  }
  return { outcome: "unexpected", status };
}

/**
 * Requests the authorized and then the restricted prepared investigation with the engineer's own
 * session, and reports how the API answered each.
 *
 * @param signal Aborts the demonstration, for example when the page closes; the returned promise
 *   then rejects, and no further request is sent.
 */
export async function runCustomerIsolation(signal: AbortSignal): Promise<CustomerIsolationResults> {
  const authorized = await send(requestAuthorized, signal);
  const restricted = await send(requestRestricted, signal);
  const results = { authorized, restricted };
  if (isolationVerdict(results) !== "observed") {
    console.warn("Customer isolation demonstration outcomes were not as expected", results);
  }
  return results;
}

/** Whether a request's HTTP status was the one expected, independently of validating its body. */
export function statusMatches(result: IsolationResult, expected: number): boolean {
  return result.status === expected;
}

/**
 * Concludes the demonstration. A success status for the restricted request means it was not
 * denied, whatever else happened. Otherwise the outcomes are `observed` only if the authorized
 * request returned its investigation, which shows the session and the API worked, and the
 * restricted request was answered `404`.
 */
export function isolationVerdict({
  authorized,
  restricted,
}: CustomerIsolationResults): IsolationVerdict {
  if (restricted.outcome === "not-denied") {
    return "not-denied";
  }
  if (authorized.outcome === "expected" && restricted.outcome === "expected") {
    return "observed";
  }
  return "inconclusive";
}

const STATUS_TEXT: Record<number, string> = {
  200: "OK",
  401: "Unauthorized",
  403: "Forbidden",
  404: "Not Found",
  500: "Internal Server Error",
  502: "Bad Gateway",
  503: "Service Unavailable",
};

/** An HTTP status with its standard reason phrase when known, such as `404 Not Found`. */
export function formatHttpStatus(status: number): string {
  const text = STATUS_TEXT[status];
  return text ? `${status} ${text}` : String(status);
}
