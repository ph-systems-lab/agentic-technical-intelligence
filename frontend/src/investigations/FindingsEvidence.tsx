import {
  ChevronDown,
  Circle,
  CircleAlert,
  CircleDot,
  ClipboardList,
  FileText,
  FlaskConical,
  Layers,
} from "lucide-react";
import { useEffect, useRef, type ReactNode } from "react";
import { Button } from "../components/ui/button";
import { Spinner } from "../components/ui/spinner";
import { cn } from "../lib/cn";
import type { StreamConnection } from "./events";
import {
  collectedEvidence,
  evidenceAnchor,
  evidenceLabel,
  numberEvidence,
  resolveCitations,
  unavailableLabel,
  type EvidenceNumbers,
} from "./evidence";
import {
  evidenceSourceLabel,
  isCustomerVerification,
  type Diagnosis,
  type EvidenceReference,
  type Finding,
  type ValidationOutcome,
} from "./investigations";
import { ReviewUnavailableNotice } from "./ReviewUnavailableNotice";

const dateTimeFormat = new Intl.DateTimeFormat(undefined, {
  dateStyle: "medium",
  timeStyle: "short",
});

/**
 * A request to open and focus a piece of collected evidence. `key` identifies the request, so
 * following the same link again is a new request.
 */
export interface EvidenceFocusRequest {
  id: string;
  key: string;
}

function Timestamp({ value }: { value: string }) {
  const date = new Date(value);
  // Formatting an invalid date throws, so an unparsable timestamp is not shown.
  if (Number.isNaN(date.getTime())) {
    return null;
  }
  return <time dateTime={value}>{dateTimeFormat.format(date)}</time>;
}

/** The safe details of a piece of evidence: its summary, source, outcome, and observation time. */
function EvidenceDetails({ evidence }: { evidence: EvidenceReference }) {
  return (
    <div className="flex flex-col gap-2">
      <p>{evidence.summary}</p>
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-muted">
        <dt>Source</dt>
        <dd className="font-mono break-all">{evidence.source}</dd>
        {evidence.outcome && (
          <>
            <dt>Outcome</dt>
            <dd>{evidence.outcome === "observed" ? "Result observed" : "Tool unavailable"}</dd>
          </>
        )}
        {evidence.observed_at && (
          <>
            <dt>Observed</dt>
            <dd>
              <Timestamp value={evidence.observed_at} />
            </dd>
          </>
        )}
        <dt>Evidence ID</dt>
        <dd className="font-mono break-all">{evidence.id}</dd>
      </dl>
    </div>
  );
}

/** An expandable evidence row, collapsed by default. */
function EvidenceRow({
  id,
  label,
  summary,
  evidence,
}: {
  id?: string;
  label: string;
  summary: ReactNode;
  evidence: EvidenceReference;
}) {
  return (
    <details
      id={id}
      aria-label={label}
      className="group rounded-md border border-border bg-surface/40 scroll-mt-6"
    >
      <summary className="flex cursor-pointer list-none items-center gap-2.5 px-3 py-2 hover:bg-elevated [&::-webkit-details-marker]:hidden">
        <FileText aria-hidden="true" className="size-4 shrink-0 text-accent" />
        {summary}
        <ChevronDown
          aria-hidden="true"
          className="ml-auto size-4 shrink-0 text-muted transition-transform group-open:rotate-180"
        />
      </summary>
      <div className="border-t border-border px-3 py-3">
        <EvidenceDetails evidence={evidence} />
      </div>
    </details>
  );
}

function UnavailableMarker({ count, total }: { count: number; total: number }) {
  return (
    <p className="self-start rounded border border-dashed border-warning/50 px-1.5 text-xs text-warning">
      {unavailableLabel(count, total)}
    </p>
  );
}

/** The evidence a finding cites, as expandable rows, with unreturned references counted. */
function FindingEvidence({ finding, numbers }: { finding: Finding; numbers: EvidenceNumbers }) {
  const { total, cited, unavailable } = resolveCitations(finding.evidence_ids, numbers);
  if (total === 0) {
    return <p className="text-muted">Cites no evidence.</p>;
  }
  return (
    <>
      {cited.map(({ number, evidence }) => {
        const label = evidenceLabel(number, evidence);
        return (
          <EvidenceRow
            key={evidence.id}
            label={label}
            evidence={evidence}
            summary={<span className="min-w-0 truncate font-medium">{label}</span>}
          />
        );
      })}
      {unavailable > 0 && <UnavailableMarker count={unavailable} total={total} />}
    </>
  );
}

function Group({
  title,
  hint,
  count,
  icon,
  children,
}: {
  title: string;
  hint: string;
  count: number;
  icon: ReactNode;
  children: ReactNode;
}) {
  return (
    <section aria-label={title} className="flex gap-3 rounded-lg border border-border bg-panel p-5">
      {icon}
      <div className="flex min-w-0 flex-1 flex-col gap-4">
        <div>
          <h2 className="text-base font-semibold">
            {title} <span className="font-normal text-muted">({count})</span>
          </h2>
          <p className="text-muted">{hint}</p>
        </div>
        {children}
      </div>
    </section>
  );
}

function FindingGroup({
  title,
  hint,
  empty,
  icon,
  marker,
  findings,
  numbers,
}: {
  title: string;
  hint: string;
  empty: string;
  icon: ReactNode;
  marker: ReactNode;
  findings: Finding[];
  numbers: EvidenceNumbers;
}) {
  return (
    <Group title={title} hint={hint} count={findings.length} icon={icon}>
      {findings.length === 0 ? (
        <p className="text-muted">{empty}</p>
      ) : (
        <ul className="flex flex-col gap-5">
          {findings.map((finding, index) => (
            <li key={index} className="flex gap-3">
              {marker}
              <div className="flex min-w-0 flex-1 flex-col gap-2">
                <p className="font-medium">{finding.statement}</p>
                <FindingEvidence finding={finding} numbers={numbers} />
              </div>
            </li>
          ))}
        </ul>
      )}
    </Group>
  );
}

const GROUP_ICON_CLASSES = "mt-0.5 size-5 shrink-0";
const MARKER_CLASSES = "mt-0.5 size-4 shrink-0";

/** How a piece of collected evidence relates to the diagnosis, if there is one. */
function citationTag(evidence: EvidenceReference, numbers: EvidenceNumbers | null): string | null {
  if (!numbers) {
    return null;
  }
  const cited = numbers.get(evidence.id);
  return cited ? `Evidence ${cited.number}` : "Not cited";
}

/**
 * A row of all collected evidence. `reviewWarning` repeats the review-unavailable warning above the
 * row, for evidence opened from a citation, which can be scrolled far below the warning at the top.
 */
function CollectedEvidenceRow({
  evidence,
  numbers,
  reviewWarning,
}: {
  evidence: EvidenceReference;
  numbers: EvidenceNumbers | null;
  reviewWarning: boolean;
}) {
  const source = evidenceSourceLabel(evidence.source);
  const tag = citationTag(evidence, numbers);
  return (
    <li className="flex flex-col gap-2">
      {reviewWarning && <ReviewUnavailableNotice />}
      <EvidenceRow
        id={evidenceAnchor(evidence.id)}
        label={tag ? `${tag}: ${source}` : source}
        evidence={evidence}
        summary={
          <>
            <span className="min-w-0 truncate font-medium">{source}</span>
            <span className="ml-auto flex shrink-0 items-center gap-2 text-xs text-muted">
              {evidence.outcome === "unavailable" && (
                <span className="text-warning">Unavailable</span>
              )}
              {tag && <span>{tag}</span>}
              {evidence.observed_at && (
                <span className="hidden sm:inline">
                  <Timestamp value={evidence.observed_at} />
                </span>
              )}
            </span>
          </>
        }
      />
    </li>
  );
}

/**
 * Opens and focuses the requested piece of collected evidence once it is shown, and scrolls it into
 * view with any warning shown above it. Evidence the diagnosis does not cite only appears when the event stream
 * replays it, so the request waits for it. When it arrives, it is opened, but only focused if
 * the focus has not moved since the request, so an engineer who started using another element
 * keeps their focus. Each request is handled once, so evidence arriving later does not take the
 * focus again. Without a request, for example after Back, the last one is forgotten, so returning
 * to it with Forward opens and focuses the evidence again.
 */
function useEvidenceFocus(request: EvidenceFocusRequest | null, evidence: EvidenceReference[]) {
  const handledKey = useRef<string | null>(null);
  // The element focused when the pending request was made, to tell whether the focus moved since.
  const pending = useRef<{ key: string; focused: Element | null } | null>(null);
  const id = request?.id;
  const key = request?.key;
  useEffect(() => {
    if (id === undefined || key === undefined) {
      handledKey.current = null;
      pending.current = null;
      return;
    }
    if (handledKey.current === key) {
      return;
    }
    if (pending.current?.key !== key) {
      pending.current = { key, focused: document.activeElement };
    }
    const row = document.getElementById(evidenceAnchor(id));
    if (row instanceof HTMLDetailsElement) {
      handledKey.current = key;
      row.open = true;
      if (document.activeElement === pending.current.focused) {
        row.querySelector("summary")?.focus({ preventScroll: true });
        row.closest("li")?.scrollIntoView?.({ block: "nearest" });
      }
    }
  }, [id, key, evidence]);
}

/**
 * How complete the list of collected evidence is, from the event stream's state:
 *
 * - `complete`: a finished investigation's stream ended after replaying all its evidence.
 * - `loading`: the stream is opening, or a finished investigation's evidence is still replaying.
 * - `live`: an unfinished investigation's evidence arrives as it is collected.
 * - `reconnecting`, `stopped`, or `interrupted`: the connection was lost or deliberately closed,
 *   so evidence may be missing.
 */
type EvidenceReplay = "complete" | "loading" | "live" | "reconnecting" | "stopped" | "interrupted";

function evidenceReplay(connection: StreamConnection, finished: boolean): EvidenceReplay {
  if (connection === "ended") {
    return "complete";
  }
  if (connection === "reconnecting" || connection === "stopped" || connection === "interrupted") {
    return connection;
  }
  return connection === "live" && !finished ? "live" : "loading";
}

const REPLAY_NOTICES: Record<"reconnecting" | "stopped" | "interrupted", string> = {
  reconnecting: "Connection lost. Reconnecting… This list may be incomplete.",
  stopped: "Live updates stopped. This list may be incomplete.",
  interrupted: "Connection interrupted. This list may be incomplete until it reconnects.",
};

/**
 * Says when the evidence list may be incomplete, with a way to reconnect after the stream stopped.
 * Not a live region: `ActivityAnnouncer` announces connection changes once for the page.
 */
function ReplayNotice({
  replay,
  onReconnect,
}: {
  replay: EvidenceReplay;
  onReconnect: () => void;
}) {
  if (replay === "loading") {
    return (
      <p className="flex items-center gap-2 text-muted">
        <Spinner className="shrink-0" />
        Loading collected evidence…
      </p>
    );
  }
  if (replay !== "reconnecting" && replay !== "stopped" && replay !== "interrupted") {
    return null;
  }
  return (
    <div className="flex flex-wrap items-center gap-3 rounded-md border border-warning/40 px-3 py-2">
      <CircleAlert aria-hidden="true" className="size-4 shrink-0 text-warning" />
      <p className="min-w-0 flex-1">{REPLAY_NOTICES[replay]}</p>
      {replay === "stopped" && <Button onClick={onReconnect}>Reconnect</Button>}
    </div>
  );
}

function emptyEvidenceMessage(replay: EvidenceReplay): string | null {
  if (replay === "complete") {
    return "No evidence was collected.";
  }
  if (replay === "live") {
    return "Evidence appears here as the investigation collects it.";
  }
  // Without a complete replay, an empty list does not mean that nothing was collected.
  return null;
}

interface FindingsEvidenceProps {
  /** The persisted diagnosis, or `null` while the investigation has none. */
  diagnosis: Diagnosis | null;
  /** The investigation's semantic validation outcome. */
  validationOutcome: ValidationOutcome | null;
  /** Shown instead of the findings while there is no diagnosis. */
  findingsMessage: string;
  /** Evidence received from the event stream, in storage order. */
  streamedEvidence: EvidenceReference[];
  /** The state of the event stream that replays the evidence. */
  connection: StreamConnection;
  /** Whether the investigation has completed or failed. */
  finished: boolean;
  /** Opens the event stream again after it stopped. */
  onReconnect: () => void;
  focusRequest: EvidenceFocusRequest | null;
}

/**
 * Findings and unconfirmed hypotheses, each with the evidence they cite, followed by all
 * collected evidence, including evidence the diagnosis does not cite. The customer verification is a
 * security check shown in Activity, so it is listed here only if the diagnosis cites it. Evidence
 * is collapsed by default. A diagnosis that semantic validation could not judge is disclosed
 * above its findings as not independently reviewed. Only the API's validated diagnosis fields and safe evidence summaries are shown; raw
 * tool results and model reasoning are never returned by the API.
 */
export function FindingsEvidence({
  diagnosis,
  validationOutcome,
  findingsMessage,
  streamedEvidence,
  connection,
  finished,
  onReconnect,
  focusRequest,
}: FindingsEvidenceProps) {
  const cited = diagnosis?.supporting_evidence ?? [];
  const numbers = diagnosis ? numberEvidence(cited) : null;
  const evidence = collectedEvidence(
    streamedEvidence.filter((item) => !isCustomerVerification(item.source)),
    cited,
  );
  useEvidenceFocus(focusRequest, evidence);
  const replay = evidenceReplay(connection, finished);
  const emptyMessage = emptyEvidenceMessage(replay);
  // Statements and summaries can hold long identifiers without spaces.
  return (
    <div className="flex flex-col gap-4 wrap-anywhere">
      {diagnosis && numbers ? (
        <>
          {validationOutcome === "unavailable" && <ReviewUnavailableNotice />}
          <FindingGroup
            title="Findings"
            hint="Statements with supporting evidence references."
            empty="No findings were reported."
            icon={
              <ClipboardList aria-hidden="true" className={cn(GROUP_ICON_CLASSES, "text-muted")} />
            }
            marker={<CircleDot aria-hidden="true" className={cn(MARKER_CLASSES, "text-muted")} />}
            findings={diagnosis.verified_facts}
            numbers={numbers}
          />
          <FindingGroup
            title="Hypotheses"
            hint="Possible explanations the evidence does not establish."
            empty="No hypotheses were proposed."
            icon={
              <FlaskConical aria-hidden="true" className={cn(GROUP_ICON_CLASSES, "text-accent")} />
            }
            marker={<Circle aria-hidden="true" className={cn(MARKER_CLASSES, "text-muted")} />}
            findings={diagnosis.hypotheses}
            numbers={numbers}
          />
        </>
      ) : (
        <section
          aria-label="Findings"
          className="rounded-lg border border-border bg-panel px-5 py-4 text-muted"
        >
          {findingsMessage}
        </section>
      )}
      <Group
        title="All collected evidence"
        hint="Everything retrieved during the investigation, including evidence the diagnosis does not cite."
        count={evidence.length}
        icon={<Layers aria-hidden="true" className={cn(GROUP_ICON_CLASSES, "text-accent")} />}
      >
        <ReplayNotice replay={replay} onReconnect={onReconnect} />
        {evidence.length === 0 ? (
          emptyMessage && <p className="text-muted">{emptyMessage}</p>
        ) : (
          <ul aria-label="All collected evidence" className="flex flex-col gap-2">
            {evidence.map((item) => (
              <CollectedEvidenceRow
                key={item.id}
                evidence={item}
                numbers={numbers}
                reviewWarning={
                  validationOutcome === "unavailable" &&
                  numbers !== null &&
                  item.id === focusRequest?.id
                }
              />
            ))}
          </ul>
        )}
      </Group>
    </div>
  );
}
