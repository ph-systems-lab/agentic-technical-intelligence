import { ApiError } from "../lib/api";

/**
 * Requests that Demo Mode demonstrations send while following the API's state: each with a
 * deadline, and repeated after transient failures.
 */

/** Delay before repeating a request that failed transiently or was refused. */
export const RETRY_DELAY_MS = 2_000;

/** How many times a request is sent before its failure or refusal is reported. */
export const MAX_ATTEMPTS = 3;

/** How long one request may go unanswered before it is abandoned and treated as failed. */
export const REQUEST_TIMEOUT_MS = 10_000;

/** Waits `ms`, or rejects as soon as `signal` aborts; no listener outlives the wait. */
export function delay(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const abort = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", abort);
      resolve();
    }, ms);
    signal.addEventListener("abort", abort, { once: true });
  });
}

/** A request that went unanswered for `REQUEST_TIMEOUT_MS`; it may still have been processed. */
export class RequestTimeoutError extends Error {}

/**
 * Sends a request that is abandoned after `REQUEST_TIMEOUT_MS`, or as soon as `parent` aborts.
 * The deadline does not rely on the request honoring its signal, so a stalled request always ends.
 */
export function withDeadline<T>(
  request: (signal: AbortSignal) => Promise<T>,
  parent: AbortSignal,
): Promise<T> {
  const controller = new AbortController();
  const abort = () => controller.abort(parent.reason);
  if (parent.aborted) {
    abort();
  }
  parent.addEventListener("abort", abort, { once: true });
  let timer: ReturnType<typeof setTimeout> | undefined;
  const deadline = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      const error = new RequestTimeoutError(`No response within ${REQUEST_TIMEOUT_MS} ms`);
      controller.abort(error);
      reject(error);
    }, REQUEST_TIMEOUT_MS);
  });
  return Promise.race([request(controller.signal), deadline]).finally(() => {
    clearTimeout(timer);
    parent.removeEventListener("abort", abort);
  });
}

/** Whether repeating the request may succeed: the API was unreachable, slow, or failed. */
export function isTransient(error: unknown): boolean {
  // `fetch` rejects with a `TypeError` when the API cannot be reached.
  return (
    error instanceof TypeError ||
    error instanceof RequestTimeoutError ||
    (error instanceof ApiError && error.status >= 500)
  );
}

/** Sends a request with a deadline, repeating it after transient failures; `onRetry` precedes each repeat. */
export async function withRetries<T>(
  request: (signal: AbortSignal) => Promise<T>,
  signal: AbortSignal,
  onRetry?: () => void,
): Promise<T> {
  for (let attempt = 1; ; attempt += 1) {
    try {
      return await withDeadline(request, signal);
    } catch (error) {
      if (signal.aborted || !isTransient(error) || attempt >= MAX_ATTEMPTS) {
        throw error;
      }
    }
    onRetry?.();
    await delay(RETRY_DELAY_MS, signal);
  }
}
