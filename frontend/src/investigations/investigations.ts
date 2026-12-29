import { apiRequest } from "../lib/api";

export type InvestigationStatus = "pending" | "running" | "completed" | "failed";

export const INVESTIGATION_STATUSES: readonly InvestigationStatus[] = [
  "pending",
  "running",
  "completed",
  "failed",
];

export const STATUS_LABELS: Record<InvestigationStatus, string> = {
  pending: "Queued",
  running: "In progress",
  completed: "Completed",
  failed: "Failed",
};

/** Text color of each status label. */
export const STATUS_CLASSES: Record<InvestigationStatus, string> = {
  pending: "text-muted",
  running: "text-foreground",
  completed: "text-success",
  failed: "text-danger",
};

/** An investigation as listed by `GET /investigations`, without its result or diagnosis. */
export interface InvestigationSummary {
  id: string;
  customer_id: string;
  customer_reference: string;
  problem_description: string;
  status: InvestigationStatus;
  created_by_engineer_id: string | null;
  created_at: string;
  updated_at: string;
}

/** The number of investigations requested per list; the API's default page size. */
export const INVESTIGATION_LIST_LIMIT = 50;

export function isInvestigationStatus(value: string | null): value is InvestigationStatus {
  return INVESTIGATION_STATUSES.includes(value as InvestigationStatus);
}

/**
 * Returns the first segment of an investigation UUID for compact display. It is not unique, so the
 * full UUID must still be used for navigation and lookups.
 */
export function shortInvestigationId(id: string): string {
  return id.split("-")[0];
}

/** Returns the path of an investigation's detail page. */
export function investigationPath(id: string): string {
  return `/investigations/${encodeURIComponent(id)}`;
}

/**
 * Lists the newest investigations the engineer may access. The API decides which customers are
 * accessible; the browser does not filter by customer access.
 *
 * @param status Only list investigations with this status.
 * @param signal Aborts the request.
 */
export function listInvestigations(
  status: InvestigationStatus | undefined,
  signal?: AbortSignal,
): Promise<InvestigationSummary[]> {
  const params = new URLSearchParams({ limit: String(INVESTIGATION_LIST_LIMIT) });
  if (status) {
    params.set("status", status);
  }
  return apiRequest<InvestigationSummary[]>(`/investigations?${params}`, { signal });
}

/** The longest problem description the API accepts. */
export const PROBLEM_DESCRIPTION_MAX_LENGTH = 10_000;

/** The fields of a new investigation sent to `POST /investigations`. */
export interface InvestigationCreate {
  customer_reference: string;
  problem_description: string;
}

/** The investigation returned by `POST /investigations`; only the fields the browser uses. */
export interface CreatedInvestigation {
  id: string;
  customer_reference: string;
  status: InvestigationStatus;
}

/**
 * Creates an investigation and queues its execution. The API checks that the engineer may access
 * the customer.
 *
 * @param investigation The customer reference and problem description.
 * @param csrfToken The session's CSRF token.
 * @throws {ApiError} With status `403` when the engineer may not access the customer.
 */
export function createInvestigation(
  investigation: InvestigationCreate,
  csrfToken: string,
): Promise<CreatedInvestigation> {
  return apiRequest<CreatedInvestigation>("/investigations", {
    method: "POST",
    body: investigation,
    csrfToken,
  });
}

/** Qualitative confidence in a diagnosis; never a calibrated probability. */
export type Confidence = "high" | "moderate" | "low" | "insufficient_evidence";

/** A diagnosis statement and the IDs of the evidence it cites. */
export interface Finding {
  statement: string;
  evidence_ids: string[];
}

/**
 * Stored evidence cited by a diagnosis, as the API shows it to engineers. `summary` is a safe,
 * human-readable description of the redacted tool result; the result itself is never returned.
 */
export interface EvidenceReference {
  id: string;
  source: string;
  outcome: "observed" | "unavailable" | null;
  summary: string;
  observed_at: string | null;
}

/**
 * An investigation's evidence-backed diagnosis, which passed the application's checks. Whether it
 * also passed semantic validation is the investigation's `validation_outcome`.
 */
export interface Diagnosis {
  confidence: Confidence;
  confidence_label: string;
  root_cause: Finding | null;
  verified_facts: Finding[];
  hypotheses: Finding[];
  limitations: string[];
  next_steps: string[];
  escalation: { recommended: boolean; reason: string | null };
  supporting_evidence: EvidenceReference[];
  created_at: string;
}

/**
 * The outcome of a finished investigation's semantic diagnosis validation, an independent model's
 * review of whether the evidence supports the diagnosis. It is separate from the diagnosis's
 * confidence.
 *
 * - `accepted`: the validator accepted the diagnosis.
 * - `unavailable`: the validator could not judge the diagnosis, which is shown as not validated.
 * - `unsuccessful`: no diagnosis passed validation; the investigation failed without one.
 * - `not_required`: the application's own insufficient-evidence diagnosis, which needs none.
 */
export type ValidationOutcome = "accepted" | "unavailable" | "unsuccessful" | "not_required";

/** An investigation as returned by `GET /investigations/{id}`; only the fields the browser uses. */
export interface InvestigationDetail {
  id: string;
  customer_reference: string;
  problem_description: string;
  status: InvestigationStatus;
  diagnosis: Diagnosis | null;
  /** `null` while unfinished, and for investigations finished without semantic validation. */
  validation_outcome: ValidationOutcome | null;
  /** When a worker first verified the engineer's customer access; `null` before, and for older runs. */
  customer_access_verified_at: string | null;
  created_at: string;
  updated_at: string;
}

/**
 * Loads an investigation with its diagnosis once it has one. The API checks that the engineer may
 * access the investigation's customer.
 *
 * @param id The investigation's UUID.
 * @param signal Aborts the request.
 * @throws {ApiError} With status `404` when the investigation does not exist or is inaccessible.
 */
export function getInvestigation(id: string, signal?: AbortSignal): Promise<InvestigationDetail> {
  return apiRequest<InvestigationDetail>(`/investigations/${encodeURIComponent(id)}`, { signal });
}

/** Readable names of the MCP tools that produce evidence. */
const TOOL_LABELS: Record<string, string> = {
  get_customer: "Customer account",
  get_api_authentication_diagnostics: "API authentication diagnostics",
  get_import_diagnostics: "Import diagnostics",
  get_service_incidents: "Service incidents",
};

const MCP_SOURCE_PREFIX = "mcp:";

/**
 * Whether evidence was produced by a diagnostic tool, as opposed to the customer verification that
 * older workflows recorded as evidence.
 */
export function isToolEvidence(source: string): boolean {
  return source.startsWith(MCP_SOURCE_PREFIX);
}

/** The source of the customer verification that older workflows recorded as evidence. */
const CUSTOMER_VERIFICATION_SOURCE = "investigation";

/**
 * Whether evidence is an older workflow's customer verification: a security check, not diagnostic
 * evidence, so it is not counted or listed as such.
 */
export function isCustomerVerification(source: string): boolean {
  return source === CUSTOMER_VERIFICATION_SOURCE;
}

/** Returns a readable name for an evidence source such as `mcp:get_customer`. */
export function evidenceSourceLabel(source: string): string {
  const tool = source.startsWith(MCP_SOURCE_PREFIX) ? source.slice(MCP_SOURCE_PREFIX.length) : "";
  return TOOL_LABELS[tool] ?? source;
}
