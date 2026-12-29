import { evidenceSourceLabel, type EvidenceReference } from "./investigations";

const ANCHOR_PREFIX = "evidence-";

/**
 * Returns the element ID of a piece of evidence in the list of all collected evidence; as a URL
 * fragment, it opens that evidence.
 */
export function evidenceAnchor(id: string): string {
  return `${ANCHOR_PREFIX}${id}`;
}

/** Returns the evidence ID of a URL fragment such as `#evidence-<id>`, or `null` for another. */
export function evidenceIdFromHash(hash: string): string | null {
  const fragment = hash.startsWith("#") ? hash.slice(1) : hash;
  if (!fragment.startsWith(ANCHOR_PREFIX) || fragment.length === ANCHOR_PREFIX.length) {
    return null;
  }
  try {
    return decodeURIComponent(fragment.slice(ANCHOR_PREFIX.length));
  } catch {
    return null;
  }
}

/** History state field keeping the identity of an evidence focus request across replacements. */
const FOCUS_KEY_STATE = "evidenceFocusKey";

interface HistoryLocation {
  key: string;
  state: unknown;
}

function stateRecord(state: unknown): Record<string, unknown> {
  return typeof state === "object" && state !== null ? (state as Record<string, unknown>) : {};
}

/**
 * Identifies the request to open the evidence named in a URL fragment: the history entry that made
 * it, unless the entry was replaced with `stateKeepingEvidenceFocus`.
 */
export function evidenceFocusKey(location: HistoryLocation): string {
  const kept = stateRecord(location.state)[FOCUS_KEY_STATE];
  return typeof kept === "string" ? kept : location.key;
}

/**
 * Returns the current entry's history state for replacing the entry without changing its fragment
 * request, for example to remove an unrelated query parameter, so the evidence is not opened and
 * focused again.
 */
export function stateKeepingEvidenceFocus(location: HistoryLocation): Record<string, unknown> {
  return { ...stateRecord(location.state), [FOCUS_KEY_STATE]: evidenceFocusKey(location) };
}

/**
 * Numbers each piece of evidence the diagnosis cites, in the order the API lists it, starting at 1.
 * The numbers come from the persisted diagnosis, so they do not change while the event stream
 * replays evidence.
 */
export type EvidenceNumbers = Map<string, { number: number; evidence: EvidenceReference }>;

export function numberEvidence(evidence: EvidenceReference[]): EvidenceNumbers {
  return new Map(evidence.map((item, index) => [item.id, { number: index + 1, evidence: item }]));
}

/** Returns the accessible label of a cited piece of evidence, such as `Evidence 1: Import diagnostics`. */
export function evidenceLabel(number: number, evidence: EvidenceReference): string {
  return `Evidence ${number}: ${evidenceSourceLabel(evidence.source)}`;
}

/**
 * Returns all collected evidence: the evidence received from the event stream in storage order,
 * followed by any evidence the diagnosis cites that the stream has not delivered yet. Each piece
 * appears once.
 */
export function collectedEvidence(
  streamed: EvidenceReference[],
  cited: EvidenceReference[],
): EvidenceReference[] {
  const seen = new Set(streamed.map((item) => item.id));
  return [...streamed, ...cited.filter((item) => !seen.has(item.id))];
}

export function unavailableLabel(count: number, total: number): string {
  if (count === total) {
    return count === 1 ? "Cited evidence unavailable" : `${count} cited evidence items unavailable`;
  }
  return count === 1 ? "1 more cited item unavailable" : `${count} more cited items unavailable`;
}

/** Splits cited evidence IDs into the evidence the API returned and a count of the rest. */
export function resolveCitations(ids: string[], numbers: EvidenceNumbers) {
  const unique = [...new Set(ids)];
  const cited = unique.flatMap((id) => numbers.get(id) ?? []);
  return { total: unique.length, cited, unavailable: unique.length - cited.length };
}
