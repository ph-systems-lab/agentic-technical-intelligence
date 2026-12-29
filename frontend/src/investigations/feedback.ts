import { apiRequest } from "../lib/api";

/** An engineer's judgment of a completed investigation's accuracy. */
export type FeedbackRating = "correct" | "partially_correct" | "incorrect";

/** The engineer's own rating of an investigation, as returned by the API. */
export interface Feedback {
  rating: FeedbackRating;
  created_at: string;
  updated_at: string;
}

/** A rating being saved, and a promise that resolves when its request settles either way. */
interface PendingSave {
  rating: FeedbackRating;
  settled: Promise<void>;
}

/**
 * Saves in progress, by investigation. They are kept outside the rating controls so that an
 * engineer who leaves an investigation and returns while a save is in progress waits for it
 * instead of starting another save that could reach the server first and be overwritten by it.
 */
const pendingSaves = new Map<string, PendingSave>();

function feedbackPath(investigationId: string): string {
  return `/investigations/${encodeURIComponent(investigationId)}/feedback`;
}

/** Returns the rating being saved for an investigation, if a save is in progress. */
export function pendingRating(investigationId: string): FeedbackRating | null {
  return pendingSaves.get(investigationId)?.rating ?? null;
}

/**
 * Reads the engineer's own rating of a completed investigation, after any save of it in progress
 * has settled, so the rating read is the one the server kept.
 *
 * @param investigationId The investigation.
 * @param signal Aborts the request.
 * @returns The rating, or `null` if the engineer has not rated the investigation.
 * @throws {ApiError} With status `404` when the investigation is unknown or inaccessible, or `409`
 *   when it is not completed.
 */
export async function getFeedback(
  investigationId: string,
  signal?: AbortSignal,
): Promise<Feedback | null> {
  await pendingSaves.get(investigationId)?.settled;
  return apiRequest<Feedback | null>(feedbackPath(investigationId), { signal });
}

/**
 * Saves the engineer's rating of a completed investigation, replacing any earlier rating. The save
 * is not aborted when the rating controls unmount: the server may already have stored it, so later
 * reads and saves of the investigation wait for it instead; see `getFeedback`. Callers must not
 * start a save while `pendingRating` reports one for the investigation.
 *
 * @param investigationId The investigation.
 * @param rating The rating.
 * @param csrfToken The session's CSRF token.
 * @returns The saved rating.
 * @throws {ApiError} With status `404` when the investigation is unknown or inaccessible, or `409`
 *   when it is not completed.
 */
export function saveFeedback(
  investigationId: string,
  rating: FeedbackRating,
  csrfToken: string,
): Promise<Feedback> {
  const request = apiRequest<Feedback>(feedbackPath(investigationId), {
    method: "PUT",
    body: { rating },
    csrfToken,
  });
  const pending: PendingSave = {
    rating,
    settled: request.then(
      () => undefined,
      () => undefined,
    ),
  };
  pendingSaves.set(investigationId, pending);
  void pending.settled.then(() => {
    if (pendingSaves.get(investigationId) === pending) {
      pendingSaves.delete(investigationId);
    }
  });
  return request;
}
