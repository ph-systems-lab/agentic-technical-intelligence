import { ChevronRight, CircleAlert, Plus } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router";
import {
  ActivityAnnouncer,
  ActivityDisclosure,
  ActivitySidePanel,
} from "../components/ActivityPanel";
import { NEW_INVESTIGATION_PATH } from "../components/layout/navigation";
import { PageContainer } from "../components/layout/PageContainer";
import { LoadingState } from "../components/LoadingState";
import { Button } from "../components/ui/button";
import { buttonClasses } from "../components/ui/button-classes";
import { PageHeader } from "../components/ui/page-header";
import { tabId, tabPanelId } from "../components/ui/tab-ids";
import { TabList, type TabItem } from "../components/ui/tabs";
import { DiagnosisOverview } from "../investigations/DiagnosisOverview";
import { evidenceFocusKey, evidenceIdFromHash } from "../investigations/evidence";
import {
  isTerminalStatus,
  laterStatus,
  useInvestigationEvents,
  type InvestigationActivity,
} from "../investigations/events";
import { FindingsEvidence, type EvidenceFocusRequest } from "../investigations/FindingsEvidence";
import {
  getInvestigation,
  shortInvestigationId,
  type InvestigationDetail,
  type InvestigationStatus,
  type ValidationOutcome,
} from "../investigations/investigations";
import { RateAccuracy } from "../investigations/RateAccuracy";
import { StatusBadge } from "../investigations/StatusBadge";
import { AiInvestigationTour } from "../demo/AiInvestigationTour";
import { SseReplayDemo } from "../demo/SseReplayDemo";
import { WorkerRecoveryDemo } from "../demo/WorkerRecoveryDemo";
import { ApiError } from "../lib/api";

const dateFormat = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

/** Longest title before the problem description is shortened; the full text stays available. */
const TITLE_MAX_LENGTH = 120;

/** Shortens `text` at a word boundary to at most `TITLE_MAX_LENGTH` characters plus an ellipsis. */
function shortTitle(text: string): string {
  if (text.length <= TITLE_MAX_LENGTH) {
    return text;
  }
  const cut = text.slice(0, TITLE_MAX_LENGTH);
  const lastSpace = cut.lastIndexOf(" ");
  return `${(lastSpace > 0 ? cut.slice(0, lastSpace) : cut).trimEnd()}…`;
}

type DetailResult =
  | { key: string; status: "loaded"; investigation: InvestigationDetail }
  | { key: string; status: "not_found" }
  | { key: string; status: "error" };

/** Whether the API rejected the ID: unknown or inaccessible (`404`) or not a UUID (`422`). */
function isNotFound(error: unknown): boolean {
  return error instanceof ApiError && (error.status === 404 || error.status === 422);
}

/**
 * Loads the persisted investigation; `attempt` changes to load it again. While it loads again, the
 * investigation loaded before stays shown.
 */
function useInvestigation(id: string, attempt: number) {
  const key = `${id}:${attempt}`;
  const [result, setResult] = useState<DetailResult | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    getInvestigation(id, controller.signal).then(
      (investigation) => setResult({ key, status: "loaded", investigation }),
      (error: unknown) => {
        // A 401 ends the session, which sends the engineer to the login page.
        if (controller.signal.aborted || (error instanceof ApiError && error.status === 401)) {
          return;
        }
        if (isNotFound(error)) {
          setResult({ key, status: "not_found" });
          return;
        }
        console.error("Loading investigation failed", error);
        setResult({ key, status: "error" });
      },
    );
    return () => controller.abort();
  }, [key, id]);

  if (result?.key === key) {
    return result;
  }
  // A result for another investigation or a failed attempt means this one is still loading.
  return result?.status === "loaded" && result.investigation.id === id ? result : null;
}

function Breadcrumb({ id }: { id: string }) {
  return (
    <nav aria-label="Breadcrumb" className="flex items-center gap-1.5">
      <Link to="/investigations" className="hover:text-foreground">
        Investigations
      </Link>
      <ChevronRight aria-hidden="true" className="size-3.5" />
      <span aria-current="page" title={id} className="truncate font-mono">
        {shortInvestigationId(id)}
      </span>
    </nav>
  );
}

/** When the meta line dates the investigation: its end once finished, otherwise its creation. */
const META_DATE_LABELS: Record<InvestigationStatus, string> = {
  pending: "Created",
  running: "Created",
  completed: "Completed",
  failed: "Failed",
};

function InvestigationMeta({ investigation }: { investigation: InvestigationDetail }) {
  const { status } = investigation;
  const date = isTerminalStatus(status) ? investigation.updated_at : investigation.created_at;
  return (
    <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-muted">
      <span title={investigation.id} className="font-mono">
        {shortInvestigationId(investigation.id)}
      </span>
      <span aria-hidden="true">·</span>
      <span>Customer: {investigation.customer_reference}</span>
      <span aria-hidden="true">·</span>
      <span>
        {META_DATE_LABELS[status]} <time dateTime={date}>{dateFormat.format(new Date(date))}</time>
      </span>
    </p>
  );
}

function StatusMessage({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section
      aria-label={title}
      className="flex flex-col items-start gap-3 rounded-lg border border-border bg-panel px-5 py-5"
    >
      <h2 className="text-base font-semibold">{title}</h2>
      {children}
    </section>
  );
}

function NewInvestigationLink() {
  return (
    <Link to={NEW_INVESTIGATION_PATH} className={buttonClasses("secondary")}>
      <Plus aria-hidden="true" className="size-4" />
      New investigation
    </Link>
  );
}

/**
 * The Overview tab: the diagnosis of a completed investigation, or why there is none yet.
 *
 * `investigation` has the current status, which the event stream may have advanced beyond the
 * loaded investigation; its diagnosis is always the loaded one. `diagnosisLoading` is set while an
 * investigation the stream reported as completed is loaded again for its diagnosis.
 */
function OverviewTab({
  investigation,
  diagnosisLoading,
}: {
  investigation: InvestigationDetail;
  diagnosisLoading: boolean;
}) {
  const { status, diagnosis, validation_outcome: validationOutcome } = investigation;
  if (status === "completed" && diagnosis) {
    return <DiagnosisOverview diagnosis={diagnosis} validationOutcome={validationOutcome} />;
  }
  if (status === "completed" && diagnosisLoading) {
    return (
      <StatusMessage title="Investigation completed">
        {/* Not a live region: ActivityAnnouncer already announces the completion. */}
        <p className="text-muted">Loading the diagnosis…</p>
      </StatusMessage>
    );
  }
  if (status === "completed") {
    return (
      <StatusMessage title="No diagnosis available">
        <p className="text-muted">This investigation completed without a stored diagnosis.</p>
      </StatusMessage>
    );
  }
  if (status === "failed" && validationOutcome === "unsuccessful") {
    return (
      <StatusMessage title="No reliable diagnosis">
        <p className="text-muted">
          The diagnosis did not pass review. You can still explore the collected evidence on the
          Findings & Evidence tab.
        </p>
        <NewInvestigationLink />
      </StatusMessage>
    );
  }
  if (status === "failed") {
    return (
      <StatusMessage title="Investigation failed">
        <p className="text-muted">
          The investigation stopped before producing a diagnosis. Start a new investigation to try
          again.
        </p>
        <NewInvestigationLink />
      </StatusMessage>
    );
  }
  return (
    <StatusMessage
      title={status === "pending" ? "Investigation queued" : "Investigation in progress"}
    >
      <p className="text-muted">The diagnosis appears here when the investigation completes.</p>
    </StatusMessage>
  );
}

/** Why the Findings & Evidence tab shows no findings, for an investigation without a diagnosis. */
function findingsMessage(
  status: InvestigationStatus,
  validationOutcome: ValidationOutcome | null,
  diagnosisLoading: boolean,
): string {
  if (status === "completed") {
    return diagnosisLoading
      ? "Loading the findings…"
      : "This investigation completed without a stored diagnosis.";
  }
  if (status === "failed" && validationOutcome === "unsuccessful") {
    return "No findings are shown because the diagnosis did not pass review.";
  }
  if (status === "failed") {
    return "The investigation stopped before producing findings.";
  }
  return "Findings appear here when the investigation completes.";
}

/**
 * Combines the persisted investigation with the stream's latest status, so the status shown is the
 * most recent one known.
 */
function currentState(investigation: InvestigationDetail, activity: InvestigationActivity) {
  const live = activity.status;
  const status = laterStatus(investigation.status, live?.status);
  const updatedAt =
    live?.status === status && Date.parse(live.updated_at) > Date.parse(investigation.updated_at)
      ? live.updated_at
      : investigation.updated_at;
  return {
    ...investigation,
    status,
    updated_at: updatedAt,
    customer_access_verified_at:
      investigation.customer_access_verified_at ?? live?.customer_access_verified_at ?? null,
  };
}

type DetailTab = "overview" | "evidence";

const TABS: readonly TabItem<DetailTab>[] = [
  { value: "overview", label: "Overview" },
  { value: "evidence", label: "Findings & Evidence", tour: "findings-evidence-tab" },
];

const TAB_ID_PREFIX = "investigation";

/** Returns the tab recorded in a history entry's state by `selectTab`, if any. */
function tabFromHistoryState(state: unknown): DetailTab | null {
  const tab = (state as { tab?: unknown } | null)?.tab;
  return tab === "overview" || tab === "evidence" ? tab : null;
}

/**
 * Derives the selected tab from the current history entry, so Back and Forward restore it. A URL
 * fragment naming evidence, such as a followed citation or a link opened in a new tab, selects the
 * Findings & Evidence tab and asks for that evidence to be opened and focused. Selecting a tab
 * replaces the current entry with one that records the tab and has no fragment, so the URL does
 * not point at evidence the page no longer shows.
 */
function useDetailTab() {
  const location = useLocation();
  const navigate = useNavigate();
  const evidenceId = evidenceIdFromHash(location.hash);
  const tab: DetailTab = evidenceId
    ? "evidence"
    : (tabFromHistoryState(location.state) ?? "overview");

  function selectTab(value: DetailTab) {
    navigate(
      { pathname: location.pathname, search: location.search },
      { replace: true, state: { tab: value } },
    );
  }

  const focusRequest: EvidenceFocusRequest | null = evidenceId
    ? { id: evidenceId, key: evidenceFocusKey(location) }
    : null;
  return { tab, selectTab, focusRequest };
}

/**
 * A tab panel that stays rendered while another tab is selected, so every tab refers to an existing
 * panel and the panel keeps its state. The `hidden` attribute removes an inactive panel and its
 * content from the keyboard order and the accessibility tree. `tabIndex` lets keyboard users reach
 * the active panel even when it has no interactive content.
 */
function DetailTabPanel({
  value,
  selected,
  children,
}: {
  value: DetailTab;
  selected: boolean;
  children: ReactNode;
}) {
  return (
    <div
      role="tabpanel"
      id={tabPanelId(TAB_ID_PREFIX, value)}
      aria-labelledby={tabId(TAB_ID_PREFIX, value)}
      tabIndex={0}
      hidden={!selected}
      className="rounded-lg"
    >
      {children}
    </div>
  );
}

const NO_EVIDENCE: ReadonlySet<string> = new Set();

/** Controls of the page's event stream, used only by the SSE Reconnection demonstration. */
interface StreamControls {
  interrupt: () => void;
  resume: (after: string) => void;
}

function InvestigationLayout({
  investigation,
  activity,
  onReconnect,
  stream,
}: {
  investigation: InvestigationDetail;
  activity: InvestigationActivity;
  onReconnect: () => void;
  stream: StreamControls;
}) {
  const { tab, selectTab, focusRequest } = useDetailTab();
  const title = shortTitle(investigation.problem_description);
  const current = currentState(investigation, activity);
  // Evidence the SSE Reconnection demonstration verified as recovered, while it runs.
  const [recovered, setRecovered] = useState<ReadonlySet<string>>(NO_EVIDENCE);
  const panel = {
    investigation: current,
    activity,
    onReconnect,
    recoveredEvidence: recovered,
    // The stream reports the end before the finished investigation is loaded again.
    awaitingFinalDetails:
      isTerminalStatus(current.status) && !isTerminalStatus(investigation.status),
  };
  // The diagnosis comes from the persisted investigation, loaded again when it ends.
  const diagnosisLoading = investigation.status !== "completed";
  const diagnosis = current.status === "completed" ? investigation.diagnosis : null;

  return (
    <div className="flex min-h-full">
      <ActivityAnnouncer status={current.status} connection={activity.connection} />
      <div className="min-w-0 flex-1">
        <div className="mx-auto w-full max-w-5xl px-4 py-6 md:px-10 md:py-8">
          <PageHeader
            title={title}
            breadcrumb={<Breadcrumb id={investigation.id} />}
            actions={<StatusBadge status={current.status} />}
            meta={<InvestigationMeta investigation={current} />}
          />
          {title !== investigation.problem_description && (
            <details className="-mt-4 mb-6 text-muted">
              <summary className="cursor-pointer hover:text-foreground">
                Full problem description
              </summary>
              <p className="mt-2 whitespace-pre-wrap text-foreground wrap-anywhere">
                {investigation.problem_description}
              </p>
            </details>
          )}
          <ActivityDisclosure {...panel} />
          <div className="mb-6 flex flex-wrap items-end justify-between gap-x-4 border-b border-border">
            <TabList
              label="Investigation"
              idPrefix={TAB_ID_PREFIX}
              tabs={TABS}
              value={tab}
              onChange={selectTab}
            />
            {/* Rated once the persisted investigation is completed, from either tab. */}
            {investigation.status === "completed" && (
              <RateAccuracy investigationId={investigation.id} />
            )}
          </div>
          <DetailTabPanel value="overview" selected={tab === "overview"}>
            <div data-tour="diagnosis">
              <OverviewTab investigation={current} diagnosisLoading={diagnosisLoading} />
            </div>
          </DetailTabPanel>
          <DetailTabPanel value="evidence" selected={tab === "evidence"}>
            <FindingsEvidence
              diagnosis={diagnosis}
              validationOutcome={current.validation_outcome}
              findingsMessage={findingsMessage(
                current.status,
                current.validation_outcome,
                diagnosisLoading,
              )}
              streamedEvidence={activity.evidence}
              connection={activity.connection}
              finished={isTerminalStatus(current.status)}
              onReconnect={onReconnect}
              // Evidence in the hidden panel cannot take the focus.
              focusRequest={tab === "evidence" ? focusRequest : null}
            />
          </DetailTabPanel>
        </div>
      </div>
      <ActivitySidePanel {...panel} />
      <AiInvestigationTour
        status={current.status}
        activity={activity}
        diagnosis={diagnosis}
        diagnosisLoading={diagnosisLoading}
      />
      <WorkerRecoveryDemo
        investigationId={investigation.id}
        status={current.status}
        evidence={activity.evidence}
      />
      <SseReplayDemo
        investigationId={investigation.id}
        status={current.status}
        activity={activity}
        interrupt={stream.interrupt}
        resume={stream.resume}
        onRecovered={setRecovered}
      />
    </div>
  );
}

function DetailError({ onRetry }: { onRetry: () => void }) {
  return (
    <div role="alert" className="flex flex-col items-start gap-4 py-6">
      <div className="flex items-center gap-2 text-base font-medium">
        <CircleAlert aria-hidden="true" className="size-5 text-danger" />
        The investigation could not be loaded
      </div>
      <p className="text-muted">Try again in a moment.</p>
      <Button onClick={onRetry}>Try again</Button>
    </div>
  );
}

/**
 * Shows an investigation's persisted state: its status, customer, and, once completed, its
 * diagnosis on the Overview tab and its findings and evidence on the Findings & Evidence tab. Both
 * tabs share the header and the activity timeline. Every load reads the stored investigation from the API,
 * which checks that the engineer may access its customer.
 *
 * Once loaded, the page follows the investigation's progress over server-sent events. When the
 * investigation ends, it is loaded again for its diagnosis. When the API refuses the stream, it is
 * also loaded again, so an ended session returns the engineer to the login page and lost access
 * shows "not found".
 */
export default function InvestigationDetailPage() {
  const { investigationId = "" } = useParams();
  const [attempt, setAttempt] = useState(0);
  const result = useInvestigation(investigationId, attempt);
  const reload = () => setAttempt((value) => value + 1);
  const loaded = result?.status === "loaded" ? result.investigation : null;
  const { activity, reconnect, interrupt, resume } = useInvestigationEvents(
    loaded ? investigationId : null,
    {
      onEnd: () => {
        if (!loaded || !isTerminalStatus(loaded.status)) {
          reload();
        }
      },
      onStopped: reload,
    },
  );

  if (loaded) {
    return (
      <InvestigationLayout
        key={loaded.id}
        investigation={loaded}
        activity={activity}
        onReconnect={reconnect}
        stream={{ interrupt, resume }}
      />
    );
  }
  return (
    <PageContainer>
      {result === null && <LoadingState label="Loading investigation…" />}
      {result?.status === "error" && <DetailError onRetry={reload} />}
      {result?.status === "not_found" && (
        <>
          <PageHeader
            title="Investigation not found"
            description="It does not exist, or you do not have access to its customer."
          />
          <Link to="/investigations" className={buttonClasses("secondary")}>
            Go to investigations
          </Link>
        </>
      )}
    </PageContainer>
  );
}
