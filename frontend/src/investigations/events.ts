import { useEffect, useEffectEvent, useState } from "react";
import { API_BASE_URL } from "../lib/api";
import {
  isInvestigationStatus,
  type EvidenceReference,
  type InvestigationStatus,
} from "./investigations";

/** Payload of the `status` and `end` events of an investigation's event stream. */
export interface StatusEvent {
  status: InvestigationStatus;
  updated_at: string;
  customer_access_verified_at: string | null;
}

/**
 * State of the connection to an investigation's event stream:
 *
 * - `connecting`: opening the stream.
 * - `live`: receiving progress.
 * - `reconnecting`: the connection was lost and the browser is reconnecting.
 * - `ended`: the investigation finished and the stream closed.
 * - `stopped`: the API refused the stream, so the browser stopped reconnecting.
 * - `interrupted`: a Demo Mode demonstration closed the stream on purpose; it resumes it later.
 */
export type StreamConnection =
  "connecting" | "live" | "reconnecting" | "ended" | "stopped" | "interrupted";

/**
 * A deliberate interruption of the stream and its resumption after the last evidence received, as
 * the SSE Reconnection demonstration uses them; see `useInvestigationEvents`.
 *
 * `boundary` is where the resumed stream's replay stands:
 *
 * - `interrupted`: the stream is closed.
 * - `pending`: the stream was opened again after `after`; evidence received now is the replay.
 * - `reached`: the stream sent its first status. The API sends the evidence stored after the
 *   cursor before its first status, so `replayed` is complete, and later evidence is live.
 * - `lost`: the connection failed before the first status, so the replay cannot be told apart.
 */
export interface StreamResumption {
  /** Increases with every interruption of the page's stream. */
  seq: number;
  /** IDs of the evidence received before the interruption, in order. */
  received: string[];
  /** The last evidence received before the interruption; the stream resumes after it. */
  after: string;
  /** IDs of the evidence events received before the boundary, as received, without removing repeats. */
  replayed: string[];
  boundary: "interrupted" | "pending" | "reached" | "lost";
}

/**
 * Payload of an `activity` event: a workflow phase that produces no evidence, such as preparing or
 * reviewing the diagnosis. It carries no content. `kind` is defined by the workflow; kinds the page
 * does not know are ignored when shown.
 */
export interface WorkflowEvent {
  id: string;
  kind: string;
  created_at: string;
}

/** An investigation's progress, as received from its event stream. */
export interface InvestigationActivity {
  connection: StreamConnection;
  /** The latest status received, or `null` before the first one. */
  status: StatusEvent | null;
  /** When the investigation started running, if the stream reported it. */
  startedAt: string | null;
  /** Stored evidence in storage order, each at most once. */
  evidence: EvidenceReference[];
  /**
   * Workflow activity in the order received, each at most once. Every stream replays all of it, so
   * events already received are recognized by their ID.
   */
  workflowEvents: WorkflowEvent[];
  /** The latest interruption and resumption of the stream, or `null` if there was none. */
  resumption: StreamResumption | null;
}

export const INITIAL_ACTIVITY: InvestigationActivity = {
  connection: "connecting",
  status: null,
  startedAt: null,
  evidence: [],
  workflowEvents: [],
  resumption: null,
};

/**
 * Returns the path of an investigation's event stream, resuming after the evidence `after` if
 * given. Pages cannot set the `Last-Event-ID` header, so a new stream passes the ID as a query
 * parameter; the browser's own reconnections still send the header, which the API prefers.
 */
export function investigationEventsUrl(id: string, after?: string): string {
  const url = `${API_BASE_URL}/investigations/${encodeURIComponent(id)}/events`;
  return after === undefined ? url : `${url}?${new URLSearchParams({ last_event_id: after })}`;
}

/** Records an evidence event of a resumed stream whose replay is still being received. */
function recordReplayed(activity: InvestigationActivity, id: string): InvestigationActivity {
  const { resumption } = activity;
  if (resumption?.boundary !== "pending") {
    return activity;
  }
  return { ...activity, resumption: { ...resumption, replayed: [...resumption.replayed, id] } };
}

/** Ends the replay of a resumed stream still receiving it, at its first status or a failure. */
function endReplay(
  activity: InvestigationActivity,
  boundary: "reached" | "lost",
): InvestigationActivity {
  const { resumption } = activity;
  if (resumption?.boundary !== "pending") {
    return activity;
  }
  return { ...activity, resumption: { ...resumption, boundary } };
}

/**
 * Adds evidence unless it was already received. A reconnecting stream replays evidence the client
 * may already have, for example after a reload or a manual reconnect.
 */
export function addEvidence(
  activity: InvestigationActivity,
  evidence: EvidenceReference,
): InvestigationActivity {
  if (activity.evidence.some((item) => item.id === evidence.id)) {
    return activity;
  }
  return { ...activity, evidence: [...activity.evidence, evidence] };
}

/**
 * Adds workflow activity unless it was already received. Every stream, including the browser's own
 * reconnections, replays all activity, so repeats are expected.
 */
export function addWorkflowEvent(
  activity: InvestigationActivity,
  event: WorkflowEvent,
): InvestigationActivity {
  if (activity.workflowEvents.some((item) => item.id === event.id)) {
    return activity;
  }
  return { ...activity, workflowEvents: [...activity.workflowEvents, event] };
}

/** Records the latest status and, the first time the investigation is seen running, its start. */
export function applyStatus(
  activity: InvestigationActivity,
  status: StatusEvent,
): InvestigationActivity {
  const startedAt = activity.startedAt ?? (status.status === "running" ? status.updated_at : null);
  return { ...activity, status, startedAt };
}

const STATUS_ORDER: Record<InvestigationStatus, number> = {
  pending: 0,
  running: 1,
  completed: 2,
  failed: 2,
};

/**
 * Returns the further-progressed of two statuses. Status only moves forward, from `pending` to
 * `running` to `completed` or `failed`, so the further one is the more recent.
 */
export function laterStatus(
  a: InvestigationStatus,
  b: InvestigationStatus | undefined,
): InvestigationStatus {
  return b !== undefined && STATUS_ORDER[b] > STATUS_ORDER[a] ? b : a;
}

export function isTerminalStatus(status: InvestigationStatus): boolean {
  return status === "completed" || status === "failed";
}

/** Whether `value` is a timestamp string that `Date` can parse. */
export function isTimestamp(value: unknown): value is string {
  return typeof value === "string" && !Number.isNaN(Date.parse(value));
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Returns the payload of a `status` or `end` event, or `null` if it lacks a known status or a
 * valid `updated_at`. A missing or invalid verification time is treated as not verified.
 */
export function toStatusEvent(value: unknown): StatusEvent | null {
  if (
    !isRecord(value) ||
    typeof value.status !== "string" ||
    !isInvestigationStatus(value.status) ||
    !isTimestamp(value.updated_at)
  ) {
    return null;
  }
  const verifiedAt = value.customer_access_verified_at;
  return {
    status: value.status,
    updated_at: value.updated_at,
    customer_access_verified_at: isTimestamp(verifiedAt) ? verifiedAt : null,
  };
}

const EVIDENCE_OUTCOMES: readonly unknown[] = ["observed", "unavailable", null];

/**
 * Returns the payload of an `evidence` event with only the fields shown to engineers, or `null` if
 * a field is missing or invalid.
 */
export function toEvidence(value: unknown): EvidenceReference | null {
  if (
    !isRecord(value) ||
    typeof value.id !== "string" ||
    value.id === "" ||
    typeof value.source !== "string" ||
    typeof value.summary !== "string" ||
    !EVIDENCE_OUTCOMES.includes(value.outcome) ||
    (value.observed_at !== null && !isTimestamp(value.observed_at))
  ) {
    return null;
  }
  return {
    id: value.id,
    source: value.source,
    outcome: value.outcome as EvidenceReference["outcome"],
    summary: value.summary,
    observed_at: value.observed_at,
  };
}

/** Returns the payload of an `activity` event, or `null` if a field is missing or invalid. */
export function toWorkflowEvent(value: unknown): WorkflowEvent | null {
  if (
    !isRecord(value) ||
    typeof value.id !== "string" ||
    value.id === "" ||
    typeof value.kind !== "string" ||
    !isTimestamp(value.created_at)
  ) {
    return null;
  }
  return { id: value.id, kind: value.kind, created_at: value.created_at };
}

/** Parses and validates an event's JSON data; logs and returns `null` for malformed data. */
function parseEventData<T>(
  event: MessageEvent<string>,
  validate: (value: unknown) => T | null,
): T | null {
  let value: unknown;
  try {
    value = JSON.parse(event.data);
  } catch {
    value = undefined;
  }
  const parsed = value === undefined ? null : validate(value);
  if (parsed === null) {
    // The data is not logged: it may contain customer information.
    console.error("Ignoring malformed investigation event", event.type);
  }
  return parsed;
}

/**
 * How the stream is opened: from the start, not at all while a demonstration has interrupted it,
 * or resuming after the evidence `after`. Every new plan opens the stream again, even if equal to
 * the previous one.
 */
type StreamPlan = { mode: "follow" } | { mode: "interrupted" } | { mode: "resume"; after: string };

interface ActivityResult {
  key: string;
  activity: InvestigationActivity;
  /** `null` until the stream is reconnected, interrupted, or resumed. */
  plan: StreamPlan | null;
}

interface StreamHandlers {
  /** Called once the investigation has finished. */
  onEnd: () => void;
  /** Called when the API refuses the stream, for example because the session ended. */
  onStopped: () => void;
}

/**
 * Follows an investigation's persisted progress through `GET /investigations/{id}/events`.
 *
 * The browser sends the session cookie with the stream, and the API checks the engineer's session
 * and customer access when the stream opens and while it is open. After a lost connection, the
 * browser reconnects with the last evidence ID it received, so the API sends only later evidence.
 * A new stream, after a reload or `reconnect`, replays all evidence; evidence already received is
 * not added again. Every stream, reconnected or new, replays all workflow activity, which is
 * likewise added once.
 *
 * When the API refuses the stream, for example with `401` or `404`, the browser cannot read the
 * status, so `onStopped` lets the caller find out by loading the investigation again.
 *
 * Only the SSE Reconnection demonstration uses `interrupt` and `resume`. `interrupt` closes the
 * stream; `resume` opens it again after the last evidence received before, so the API replays
 * only the evidence stored meanwhile, recorded in `activity.resumption`. The resumed stream then
 * behaves like any other: the browser reconnects it on its own after a lost connection, sending
 * the last evidence ID it received. Both are ignored when they do not apply, so calling them again
 * is harmless.
 *
 * @param id The investigation's UUID, or `null` to not follow any investigation.
 * @param handlers Called when the investigation ends or the stream stops.
 * @returns The activity received; `reconnect`, which opens the stream again after it stopped;
 *   `interrupt`, which closes a live stream that has received evidence; and `resume`, which
 *   reopens an interrupted stream after the evidence `after`.
 */
export function useInvestigationEvents(id: string | null, handlers: StreamHandlers) {
  const [result, setResult] = useState<ActivityResult | null>(null);
  const handleEnd = useEffectEvent(handlers.onEnd);
  const handleStopped = useEffectEvent(handlers.onStopped);
  const current = id !== null && result?.key === id ? result : null;
  const plan = current?.plan ?? null;

  useEffect(() => {
    if (id === null || plan?.mode === "interrupted") {
      return;
    }
    // Events of a closed stream, such as one closed by `interrupt`, never change the activity.
    let active = true;
    const update = (change: (activity: InvestigationActivity) => InvestigationActivity) => {
      if (active) {
        setResult((latest) =>
          latest?.key === id
            ? { ...latest, activity: change(latest.activity) }
            : { key: id, activity: change(INITIAL_ACTIVITY), plan: null },
        );
      }
    };
    const setConnection = (connection: StreamConnection) =>
      update((activity) => ({ ...activity, connection }));

    const after = plan?.mode === "resume" ? plan.after : undefined;
    const source = new EventSource(investigationEventsUrl(id, after));
    source.onopen = () => setConnection("live");
    source.onerror = () => {
      if (!active) {
        return;
      }
      update((activity) => endReplay(activity, "lost"));
      if (source.readyState !== EventSource.CLOSED) {
        setConnection("reconnecting");
        return;
      }
      console.warn("Investigation event stream stopped", id);
      setConnection("stopped");
      handleStopped();
    };
    source.addEventListener("evidence", (event: MessageEvent<string>) => {
      const evidence = parseEventData(event, toEvidence);
      if (evidence) {
        update((activity) => addEvidence(recordReplayed(activity, evidence.id), evidence));
      }
    });
    // Activity has no event ID, so it never moves the cursor the browser resumes evidence from.
    source.addEventListener("activity", (event: MessageEvent<string>) => {
      const workflowEvent = parseEventData(event, toWorkflowEvent);
      if (workflowEvent) {
        update((activity) => addWorkflowEvent(activity, workflowEvent));
      }
    });
    source.addEventListener("status", (event: MessageEvent<string>) => {
      const status = parseEventData(event, toStatusEvent);
      if (status) {
        update((activity) => applyStatus(endReplay(activity, "reached"), status));
      }
    });
    source.addEventListener("end", (event: MessageEvent<string>) => {
      // Closing before the API closes the stream keeps the browser from reconnecting.
      source.close();
      if (!active) {
        return;
      }
      const status = parseEventData(event, toStatusEvent);
      update((activity) => ({
        ...(status ? applyStatus(endReplay(activity, "reached"), status) : activity),
        connection: "ended",
      }));
      handleEnd();
    });
    return () => {
      active = false;
      source.close();
    };
  }, [id, plan]);

  /** Changes the activity and plan together, from the latest state, for the current investigation. */
  const change = (next: (latest: ActivityResult) => ActivityResult) => {
    if (id !== null) {
      setResult((latest) =>
        next(latest?.key === id ? latest : { key: id, activity: INITIAL_ACTIVITY, plan: null }),
      );
    }
  };

  const reconnect = () =>
    change(({ key, activity }) => ({
      key,
      // A replay still being received can no longer be told apart from a full one.
      activity: { ...endReplay(activity, "lost"), connection: "connecting" },
      plan: { mode: "follow" },
    }));

  const interrupt = () =>
    change((latest) => {
      const { activity } = latest;
      const received = activity.evidence.map((item) => item.id);
      const after = received.at(-1);
      if (activity.connection !== "live" || after === undefined) {
        return latest;
      }
      const resumption: StreamResumption = {
        seq: (activity.resumption?.seq ?? 0) + 1,
        received,
        after,
        replayed: [],
        boundary: "interrupted",
      };
      return {
        ...latest,
        activity: { ...activity, connection: "interrupted", resumption },
        plan: { mode: "interrupted" },
      };
    });

  const resume = (after: string) =>
    change((latest) => {
      const { activity } = latest;
      const { resumption } = activity;
      if (
        latest.plan?.mode !== "interrupted" ||
        resumption?.boundary !== "interrupted" ||
        resumption.after !== after
      ) {
        return latest;
      }
      return {
        ...latest,
        activity: {
          ...activity,
          connection: "connecting",
          resumption: { ...resumption, boundary: "pending" },
        },
        plan: { mode: "resume", after },
      };
    });

  return { activity: current?.activity ?? INITIAL_ACTIVITY, reconnect, interrupt, resume };
}
