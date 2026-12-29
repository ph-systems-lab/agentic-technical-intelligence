import type { StreamConnection, StreamResumption } from "../investigations/events";
import type { EvidenceReference, InvestigationStatus } from "../investigations/investigations";
import { apiRequest } from "../lib/api";

/** How much evidence the investigation stored after the last evidence the stream received. */
export interface StreamReplayProbe {
  investigation_id: string;
  investigation_status: InvestigationStatus;
  evidence_after: number;
}

/**
 * Asks the API how much evidence the demo operator's investigation stored after `after`.
 *
 * @param id The investigation's UUID.
 * @param after The ID of the last evidence the stream received.
 * @param signal Aborts the request.
 * @returns The investigation's status and the number of evidence records stored after `after`.
 * @throws {ApiError} With status `422` when `after` is not the investigation's evidence, and `404`
 *   when the investigation is not the operator's or while Demo Mode is disabled.
 */
export function getStreamReplayProbe(
  id: string,
  after: string,
  signal?: AbortSignal,
): Promise<StreamReplayProbe> {
  const query = new URLSearchParams({ after });
  return apiRequest<StreamReplayProbe>(`/demo/sse-replay/${encodeURIComponent(id)}?${query}`, {
    signal,
  });
}

/**
 * What the resumed stream showed:
 *
 * - `recovered`: the API confirmed missed evidence before the stream resumed, and the stream sent
 *   at least that much valid evidence, all of it new to the page, which shows each exactly once, in
 *   order, after the evidence received before the interruption.
 * - `nothing_missed`: it reconnected, and no evidence was stored during the interruption.
 * - `incomplete`: it sent less valid evidence than the API confirmed as missed, or evidence the API
 *   had not confirmed before the stream resumed, so recovery is not verified.
 * - `not_cursor_replay`: it sent evidence the page had already received, or repeated evidence, so
 *   the API did not resume after the last evidence received.
 * - `stream_lost`: the connection failed before the replay was complete.
 */
export type ReplayOutcome =
  | { kind: "recovered"; evidenceIds: string[] }
  | { kind: "nothing_missed" }
  | { kind: "incomplete"; confirmed: number; replayed: number }
  | { kind: "not_cursor_replay" }
  | { kind: "stream_lost" };

function startsWith(items: readonly string[], prefix: readonly string[], offset = 0): boolean {
  return prefix.every((item, index) => items[offset + index] === item);
}

/**
 * Checks a resumed stream's replay against the evidence the page shows and the missed evidence the
 * API confirmed, using only the evidence IDs the stream actually sent. Evidence events with
 * invalid data are not recorded as replayed, so they never count toward recovery.
 *
 * @param resumption The interruption and resumption recorded by the event stream.
 * @param evidence The evidence the page shows, in order.
 * @param confirmed How much evidence the API last reported stored after the cursor before the
 *   stream resumed, or `null` if it had not answered.
 * @returns The outcome, or `null` while the stream is interrupted or still replaying.
 */
export function replayOutcome(
  resumption: StreamResumption,
  evidence: readonly EvidenceReference[],
  confirmed: number | null,
): ReplayOutcome | null {
  const { boundary, received, replayed } = resumption;
  if (boundary === "interrupted" || boundary === "pending") {
    return null;
  }
  if (boundary === "lost") {
    return { kind: "stream_lost" };
  }
  const known = new Set(received);
  if (replayed.some((id) => known.has(id)) || new Set(replayed).size !== replayed.length) {
    return { kind: "not_cursor_replay" };
  }
  const shown = evidence.map((item) => item.id);
  if (!startsWith(shown, received) || !startsWith(shown, replayed, received.length)) {
    return { kind: "not_cursor_replay" };
  }
  const missed = confirmed ?? 0;
  if (missed === 0 && replayed.length === 0) {
    return { kind: "nothing_missed" };
  }
  // More than confirmed is fine: evidence may be stored between the last answer and the resume.
  if (missed === 0 || replayed.length < missed) {
    return { kind: "incomplete", confirmed: missed, replayed: replayed.length };
  }
  return { kind: "recovered", evidenceIds: [...replayed] };
}

/** `count` followed by `noun`, in the plural unless `count` is 1. */
export function plural(count: number, noun: string): string {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

const CONNECTION_DETAILS: Record<StreamConnection, string> = {
  connecting: "Reconnecting to live updates…",
  live: "Live connection restored",
  reconnecting: "Connection lost again; the browser is reconnecting…",
  // Whether the missed evidence was recovered is the verified outcome's to say, not the stream's.
  ended: "The investigation has finished",
  stopped: "Live updates stopped",
  interrupted: "Connection interrupted",
};

/** Describes the page's stream connection as it is now, never as it is assumed to be. */
export function connectionDetail(connection: StreamConnection): string {
  return CONNECTION_DETAILS[connection];
}
