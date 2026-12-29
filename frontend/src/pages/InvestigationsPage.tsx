import { CircleAlert, Plus } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { NEW_INVESTIGATION_PATH } from "../components/layout/navigation";
import { PageContainer } from "../components/layout/PageContainer";
import { LoadingState } from "../components/LoadingState";
import { Button } from "../components/ui/button";
import { buttonClasses } from "../components/ui/button-classes";
import { PageHeader } from "../components/ui/page-header";
import {
  INVESTIGATION_LIST_LIMIT,
  INVESTIGATION_STATUSES,
  investigationPath,
  isInvestigationStatus,
  listInvestigations,
  shortInvestigationId,
  STATUS_CLASSES,
  STATUS_LABELS,
  type InvestigationStatus,
  type InvestigationSummary,
} from "../investigations/investigations";
import { ApiError } from "../lib/api";
import { cn } from "../lib/cn";

const STATUS_PARAM = "status";

const dateFormat = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

type ListResult =
  | { key: string; status: "loaded"; investigations: InvestigationSummary[] }
  | { key: string; status: "error" };

/** How long to wait after a list request finishes before refreshing the list. */
const LIST_REFRESH_INTERVAL_MS = 3000;

function isPageVisible() {
  return document.visibilityState === "visible";
}

/**
 * Loads the list for `status` and refreshes it while the page is visible; `attempt` changes to
 * load it again. Only one request runs at a time, so a response is never older than the list shown.
 */
function useInvestigationList(status: InvestigationStatus | undefined, attempt: number) {
  const key = `${status ?? "all"}:${attempt}`;
  const [result, setResult] = useState<ListResult | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    let loading = false;
    let refreshTimer: ReturnType<typeof setTimeout> | undefined;

    function scheduleRefresh() {
      clearTimeout(refreshTimer);
      if (!controller.signal.aborted && isPageVisible()) {
        refreshTimer = setTimeout(load, LIST_REFRESH_INTERVAL_MS);
      }
    }

    async function load() {
      if (loading) {
        return;
      }
      loading = true;
      clearTimeout(refreshTimer);
      try {
        const investigations = await listInvestigations(status, controller.signal);
        // A late response for an earlier filter, attempt, or mounted page is ignored.
        if (controller.signal.aborted) {
          return;
        }
        setResult({ key, status: "loaded", investigations });
      } catch (error: unknown) {
        // A 401 ends the session, which sends the engineer to the login page.
        if (controller.signal.aborted || (error instanceof ApiError && error.status === 401)) {
          return;
        }
        console.error("Listing investigations failed", error);
        // A failed refresh keeps the list already shown; the next refresh may succeed.
        setResult((current) =>
          current?.key === key && current.status === "loaded" ? current : { key, status: "error" },
        );
      } finally {
        loading = false;
      }
      scheduleRefresh();
    }

    function handleVisibilityChange() {
      if (isPageVisible()) {
        void load();
      } else {
        clearTimeout(refreshTimer);
      }
    }

    document.addEventListener("visibilitychange", handleVisibilityChange);
    void load();
    return () => {
      controller.abort();
      clearTimeout(refreshTimer);
      document.removeEventListener("visibilitychange", handleVisibilityChange);
    };
  }, [key, status]);

  // A result for an earlier filter or attempt means the current one is still loading.
  return result?.key === key ? result : null;
}

function StatusFilter({ selected }: { selected: InvestigationStatus | undefined }) {
  const options: { label: string; status?: InvestigationStatus }[] = [
    { label: "All" },
    ...INVESTIGATION_STATUSES.map((status) => ({ label: STATUS_LABELS[status], status })),
  ];

  return (
    <nav aria-label="Filter by status" className="mb-6 flex flex-wrap gap-1">
      {options.map(({ label, status }) => {
        const active = status === selected;
        return (
          <Link
            key={label}
            to={status ? `?${STATUS_PARAM}=${status}` : "/investigations"}
            aria-current={active ? "page" : undefined}
            className={cn(
              "rounded-md px-2.5 py-1 font-medium transition-colors",
              active ? "bg-elevated text-foreground" : "text-muted hover:text-foreground",
            )}
          >
            {label}
          </Link>
        );
      })}
    </nav>
  );
}

function InvestigationRow({ investigation }: { investigation: InvestigationSummary }) {
  const createdAt = new Date(investigation.created_at);
  return (
    <li>
      <Link
        to={investigationPath(investigation.id)}
        className="flex items-start justify-between gap-4 rounded-lg px-3 py-4 transition-colors hover:bg-elevated"
      >
        <div className="flex min-w-0 flex-col gap-1">
          <span className="truncate text-base font-medium">
            {investigation.problem_description}
          </span>
          <span className="text-muted">
            <span title={investigation.id}>
              <span aria-hidden="true" className="font-mono">
                {shortInvestigationId(investigation.id)}
              </span>
              <span className="sr-only">Investigation {investigation.id}</span>
            </span>{" "}
            · {investigation.customer_reference} ·{" "}
            <time dateTime={investigation.created_at}>{dateFormat.format(createdAt)}</time>
          </span>
        </div>
        <span className={cn("shrink-0 font-medium", STATUS_CLASSES[investigation.status])}>
          {STATUS_LABELS[investigation.status]}
        </span>
      </Link>
    </li>
  );
}

function ListError({ onRetry }: { onRetry: () => void }) {
  return (
    <div role="alert" className="flex flex-col items-start gap-4 py-6">
      <div className="flex items-center gap-2 text-base font-medium">
        <CircleAlert aria-hidden="true" className="size-5 text-danger" />
        Investigations could not be loaded
      </div>
      <p className="text-muted">Try again in a moment.</p>
      <Button onClick={onRetry}>Try again</Button>
    </div>
  );
}

function InvestigationList({ investigations }: { investigations: InvestigationSummary[] }) {
  if (investigations.length === 0) {
    return <p className="py-6 text-muted">No investigations found.</p>;
  }
  return (
    <>
      <ul aria-label="Investigations" className="-mx-3 flex flex-col">
        {investigations.map((investigation) => (
          <InvestigationRow key={investigation.id} investigation={investigation} />
        ))}
      </ul>
      {investigations.length >= INVESTIGATION_LIST_LIMIT && (
        <p className="mt-4 text-muted">
          Showing the {INVESTIGATION_LIST_LIMIT} most recent investigations.
        </p>
      )}
    </>
  );
}

/** Lists the investigations the API allows the engineer to access, newest first. */
export default function InvestigationsPage() {
  const [searchParams] = useSearchParams();
  const statusParam = searchParams.get(STATUS_PARAM);
  const status = isInvestigationStatus(statusParam) ? statusParam : undefined;
  const [attempt, setAttempt] = useState(0);
  const result = useInvestigationList(status, attempt);

  return (
    <PageContainer>
      <PageHeader
        title="Investigations"
        actions={
          <Link to={NEW_INVESTIGATION_PATH} className={buttonClasses("secondary")}>
            <Plus aria-hidden="true" className="size-4" />
            New
          </Link>
        }
      />
      <StatusFilter selected={status} />
      {result === null && <LoadingState label="Loading investigations…" />}
      {result?.status === "error" && <ListError onRetry={() => setAttempt((value) => value + 1)} />}
      {result?.status === "loaded" && <InvestigationList investigations={result.investigations} />}
    </PageContainer>
  );
}
