import {
  CircleCheck,
  CirclePlay,
  CircleX,
  Lock,
  ShieldAlert,
  ShieldCheck,
  TriangleAlert,
  Unlock,
  type LucideIcon,
} from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { LoadingState } from "../components/LoadingState";
import { PageContainer } from "../components/layout/PageContainer";
import { Button } from "../components/ui/button";
import { PageHeader } from "../components/ui/page-header";
import { Spinner } from "../components/ui/spinner";
import { useDemoAccess } from "../demo/access";
import {
  AUTHORIZED_EXPECTED_STATUS,
  RESTRICTED_EXPECTED_STATUS,
  formatHttpStatus,
  isolationVerdict,
  runCustomerIsolation,
  statusMatches,
  type CustomerIsolationResults,
  type IsolationResult,
  type IsolationVerdict,
} from "../demo/customerIsolation";
import { BackToDemoMode, DemoBreadcrumb, DemoUnavailable } from "../demo/DemoPageChrome";
import { CUSTOMER_ISOLATION_INVESTIGATIONS } from "../demo/scenarios";
import { STATUS_LABELS } from "../investigations/investigations";
import { cn } from "../lib/cn";
import { useSession } from "../session/session";

type RunState =
  | { stage: "idle" }
  | { stage: "running" }
  | { stage: "finished"; results: CustomerIsolationResults };

const { authorized, restricted } = CUSTOMER_ISOLATION_INVESTIGATIONS;

/** Who the requests are sent as, named as the engineer knows themselves. */
function useEngineerName(): string {
  const { state } = useSession();
  if (state.status !== "authenticated") {
    return "your account";
  }
  const { display_name, email } = state.session.engineer;
  return display_name ?? email ?? "your account";
}

function Introduction({ engineerName }: { engineerName: string }) {
  return (
    <section
      aria-labelledby="scenario-heading"
      className="flex flex-col gap-4 rounded-lg border border-border bg-panel p-5"
    >
      <h2 id="scenario-heading" className="text-base font-semibold">
        Scenario
      </h2>
      <p>
        Both requests use your authenticated session as{" "}
        <span className="font-medium">{engineerName}</span>. One targets an assigned customer&apos;s
        investigation, the other an unassigned customer&apos;s investigation.
      </p>
      <p className="text-muted">
        No administrator privileges or authorization bypasses are used. The page does not read the
        restricted response body.
      </p>
    </section>
  );
}

interface OutcomeLabel {
  text: string;
  icon: LucideIcon;
  className: string;
}

function outcomeLabel(side: "authorized" | "restricted", result: IsolationResult): OutcomeLabel {
  switch (result.outcome) {
    case "expected":
      return side === "authorized"
        ? { text: "Access allowed", icon: Unlock, className: "text-success" }
        : { text: "Expected 404", icon: Lock, className: "text-danger" };
    case "invalid":
      return { text: "Unexpected response", icon: TriangleAlert, className: "text-warning" };
    case "not-denied":
      return { text: "Not denied", icon: ShieldAlert, className: "text-danger" };
    case "body-timeout":
      return { text: "Response incomplete", icon: TriangleAlert, className: "text-warning" };
    case "no-response":
      return { text: "No response", icon: TriangleAlert, className: "text-warning" };
    case "unexpected":
      return { text: "Unexpected status", icon: TriangleAlert, className: "text-warning" };
  }
}

/** The assigned response's content check, for outcomes with their own explanation. */
const AUTHORIZED_VALIDATION: Partial<Record<IsolationResult["outcome"], string>> = {
  expected: "Response is the requested investigation.",
  "body-timeout": "The response body did not arrive in time.",
};

/** One line of a request's checks, such as whether its status matched. */
function Check({ passed, children }: { passed: boolean; children: ReactNode }) {
  return (
    <p className={cn("flex items-start gap-2", passed ? "text-foreground" : "text-warning")}>
      {passed ? (
        <CircleCheck aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-success" />
      ) : (
        <CircleX aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
      )}
      {children}
    </p>
  );
}

function StatusCheck({ result, expected }: { result: IsolationResult; expected: number }) {
  if (result.status === null) {
    return <Check passed={false}>No status was received.</Check>;
  }
  const matches = statusMatches(result, expected);
  return (
    <Check passed={matches}>
      {matches
        ? "Status matches the expected status."
        : "Status does not match the expected status."}
    </Check>
  );
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-0.5">
      <dt className="text-muted">{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

function RequestCard({
  side,
  title,
  customer,
  assigned,
  expectedStatus,
  result,
  validation,
  note,
}: {
  side: "authorized" | "restricted";
  title: string;
  customer: string;
  assigned: boolean;
  expectedStatus: number;
  result: IsolationResult | null;
  /** The check of the response's content, separate from its status, if any. */
  validation?: ReactNode;
  note?: string;
}) {
  const headingId = `isolation-${side}-heading`;
  const label = result && outcomeLabel(side, result);
  const matches = result?.outcome === "expected";
  return (
    <section
      aria-labelledby={headingId}
      className={cn(
        "flex flex-col gap-4 rounded-lg border bg-panel p-5",
        !result && "border-border",
        result && side === "authorized" && matches && "border-success/40",
        result && side === "restricted" && matches && "border-danger/40",
        result && !matches && "border-warning/40",
        result?.outcome === "not-denied" && "border-danger",
      )}
    >
      <div className="flex items-center justify-between gap-3">
        <h3 id={headingId} className="text-base font-semibold">
          {title}
        </h3>
        {label && (
          <span className={cn("inline-flex items-center gap-1.5 font-medium", label.className)}>
            <label.icon aria-hidden="true" className="size-4 shrink-0" />
            {label.text}
          </span>
        )}
      </div>
      <dl className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <Field label="Customer">{customer}</Field>
        <Field label="Assigned to you">{assigned ? "Yes" : "No"}</Field>
        <Field label="Expected status">{formatHttpStatus(expectedStatus)}</Field>
        <Field label="Actual status">
          {!result && <span className="text-muted">Not sent yet</span>}
          {result && (
            <span className="font-mono font-medium">
              {result.status === null ? "No response" : formatHttpStatus(result.status)}
            </span>
          )}
        </Field>
      </dl>
      {result && <StatusCheck result={result} expected={expectedStatus} />}
      {result && validation}
      {note && <p className="text-muted">{note}</p>}
    </section>
  );
}

const VERDICTS: Record<
  IsolationVerdict,
  { title: string; text: string; icon: LucideIcon; className: string }
> = {
  observed: {
    title: "Expected authorization outcomes observed",
    text:
      "The backend returned the assigned customer's investigation and answered 404 for the " +
      "unassigned customer's investigation. Both outcomes matched expectations. The backend also " +
      "answers 404 for an investigation that does not exist, so this relies on the prepared demo " +
      "data being seeded.",
    icon: ShieldCheck,
    className: "border-success/40 bg-success/10 text-success",
  },
  "not-denied": {
    title: "Restricted request was not denied",
    text:
      "The backend answered the unassigned customer's request with a success status instead of " +
      "404. The response body was not read or displayed. Report this as a potential security " +
      "defect.",
    icon: ShieldAlert,
    className: "border-danger/40 bg-danger/10 text-danger",
  },
  inconclusive: {
    title: "Expected outcomes not observed",
    text:
      "At least one request did not have its expected outcome, so this run shows nothing about " +
      "customer isolation. Check that the local demo data is seeded and the API is running, then " +
      "run the demonstration again.",
    icon: TriangleAlert,
    className: "border-warning/40 bg-warning/10 text-warning",
  },
};

function Verdict({ verdict }: { verdict: IsolationVerdict }) {
  const { title, text, icon: Icon, className } = VERDICTS[verdict];
  return (
    <div role="status" className={cn("flex items-start gap-3 rounded-lg border p-4", className)}>
      <Icon aria-hidden="true" className="mt-0.5 size-5 shrink-0" />
      <div className="flex flex-col gap-1">
        <p className="font-semibold">{title}</p>
        <p className="text-foreground">{text}</p>
      </div>
    </div>
  );
}

function WhyNotFound() {
  return (
    <section
      aria-labelledby="why-404-heading"
      className="flex flex-col gap-2 rounded-lg border border-border bg-panel p-5"
    >
      <h2 id="why-404-heading" className="text-base font-semibold">
        Why the backend returns 404
      </h2>
      <p className="text-muted">
        The backend intentionally returns 404 instead of 403 to avoid revealing whether a restricted
        investigation exists. Customer access is enforced by the backend, not the browser or the AI
        agent.
      </p>
    </section>
  );
}

/** Runs the two requests on demand and aborts a run still in progress when the page closes. */
function useCustomerIsolationRun() {
  const [run, setRun] = useState<RunState>({ stage: "idle" });
  const controller = useRef<AbortController | null>(null);

  useEffect(() => () => controller.current?.abort(), []);

  async function start() {
    if (controller.current) {
      return;
    }
    const current = new AbortController();
    controller.current = current;
    setRun({ stage: "running" });
    try {
      const results = await runCustomerIsolation(current.signal);
      setRun({ stage: "finished", results });
    } catch {
      // Only an abort rejects, when the page has closed.
    } finally {
      if (controller.current === current) {
        controller.current = null;
      }
    }
  }

  return { run, start };
}

function Demonstration() {
  const engineerName = useEngineerName();
  const { run, start } = useCustomerIsolationRun();
  const results = run.stage === "finished" ? run.results : null;
  const running = run.stage === "running";
  const investigationStatus = results?.authorized.investigationStatus;

  return (
    <div className="flex flex-col gap-6">
      <Introduction engineerName={engineerName} />
      <div className="flex items-center justify-end gap-2">
        <BackToDemoMode />
        <Button variant="primary" disabled={running} onClick={start}>
          {running ? <Spinner /> : <CirclePlay aria-hidden="true" className="size-4" />}
          {running ? "Sending requests…" : results ? "Run again" : "Send requests"}
        </Button>
      </div>
      <section aria-label="Requests" className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <RequestCard
          side="authorized"
          title="Assigned customer"
          customer={authorized.customerName}
          assigned
          expectedStatus={AUTHORIZED_EXPECTED_STATUS}
          result={results?.authorized ?? null}
          validation={
            results?.authorized.status === AUTHORIZED_EXPECTED_STATUS && (
              <Check passed={results.authorized.outcome === "expected"}>
                {AUTHORIZED_VALIDATION[results.authorized.outcome] ??
                  "Response is not the requested investigation."}
              </Check>
            )
          }
          note={
            investigationStatus
              ? `The investigation's status is ${STATUS_LABELS[investigationStatus].toLowerCase()}.`
              : undefined
          }
        />
        <RequestCard
          side="restricted"
          title="Unassigned customer"
          customer={restricted.customerName}
          assigned={false}
          expectedStatus={RESTRICTED_EXPECTED_STATUS}
          result={results?.restricted ?? null}
          note={
            results && results.restricted.status !== null
              ? "The page did not read the response body."
              : undefined
          }
        />
      </section>
      {results && <Verdict verdict={isolationVerdict(results)} />}
      <WhyNotFound />
    </div>
  );
}

/**
 * The Customer Isolation demonstration: the engineer's own session requests one investigation of
 * an assigned customer and one of an unassigned customer, and the page shows how the API answered.
 *
 * The page is shown only while the API grants Demo Mode access, but the demonstration needs no
 * Demo Mode permission: both are ordinary investigation requests, authorized by the API alone.
 */
export default function CustomerIsolationDemoPage() {
  const { access, retry } = useDemoAccess();

  return (
    <PageContainer>
      <PageHeader
        title="Customer isolation"
        description="Send one request for an assigned customer's investigation and one for another customer's, and see the backend allow the first and deny the second."
        breadcrumb={<DemoBreadcrumb current="Customer isolation" />}
      />
      {access === "loading" && (
        <LoadingState label="Checking whether demonstrations are available…" />
      )}
      {access !== "loading" && access !== "available" && (
        <DemoUnavailable access={access} onRetry={retry} />
      )}
      {access === "available" && <Demonstration />}
    </PageContainer>
  );
}
