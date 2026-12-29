import {
  CircleAlert,
  CirclePlay,
  Lock,
  RotateCcw,
  Sparkles,
  Wifi,
  type LucideIcon,
} from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router";
import { DEMO_MODE_PATH } from "../components/layout/navigation";
import { PageContainer } from "../components/layout/PageContainer";
import { Button } from "../components/ui/button";
import { buttonClasses } from "../components/ui/button-classes";
import { PageHeader } from "../components/ui/page-header";
import { Spinner } from "../components/ui/spinner";
import { useDemoAccess, type DemoAccess } from "../demo/access";
import {
  AI_INVESTIGATION_DEMO_PATH,
  CUSTOMER_ISOLATION_DEMO_PATH,
  SSE_REPLAY_SCENARIO,
  SSE_REPLAY_TOUR,
  WORKER_RECOVERY_SCENARIO,
  WORKER_RECOVERY_TOUR,
} from "../demo/scenarios";
import {
  useDemoLaunch,
  useDemoPageVisit,
  type DemoLaunch,
  type DemoPageVisit,
} from "../demo/useDemoLaunch";

interface Demonstration {
  id: string;
  title: string;
  description: string;
  icon: LucideIcon;
  /** The demonstration's page, once it can be run. */
  path?: string;
  /** Started directly from this page instead, once it can be run. */
  launch?: DemoLaunch;
}

const DEMONSTRATIONS: Demonstration[] = [
  {
    id: "ai-investigation",
    title: "AI investigation",
    description:
      "Run a complete investigation for a prepared customer issue, from evidence collection to diagnosis.",
    icon: Sparkles,
    path: AI_INVESTIGATION_DEMO_PATH,
  },
  {
    id: "worker-recovery",
    title: "Worker recovery",
    description:
      "See how the platform recovers when a worker is interrupted during an investigation.",
    icon: RotateCcw,
    launch: {
      pagePath: DEMO_MODE_PATH,
      scenario: WORKER_RECOVERY_SCENARIO,
      tour: WORKER_RECOVERY_TOUR,
    },
  },
  {
    id: "sse-reconnection",
    title: "SSE reconnection",
    description: "Observe how the event stream handles a disconnect and replays missed events.",
    icon: Wifi,
    launch: {
      pagePath: DEMO_MODE_PATH,
      scenario: SSE_REPLAY_SCENARIO,
      tour: SSE_REPLAY_TOUR,
    },
  },
  {
    id: "customer-isolation",
    title: "Customer isolation",
    description:
      "Verify that customer access is strictly enforced by attempting to access a customer you are not assigned to.",
    icon: Lock,
    path: CUSTOMER_ISOLATION_DEMO_PATH,
  },
];

const ACCESS_NOTICE_ID = "demo-access-notice";

const ACCESS_NOTICES: Record<DemoAccess, string> = {
  loading: "Checking whether demonstrations are available…",
  available: "Demo mode is enabled for your account.",
  forbidden: "Your account is not authorized to run demonstrations.",
  disabled: "Demo mode is not enabled in this environment.",
  error: "Demo mode availability could not be checked. Try again later.",
};

const RUN_BUTTON_CLASSES = "shrink-0 self-start sm:self-auto";

function RunDemonstration({ path, describedBy }: { path?: string; describedBy: string }) {
  const content = (
    <>
      <CirclePlay aria-hidden="true" className="size-4" />
      Run demonstration
    </>
  );
  if (path) {
    return (
      <Link
        to={path}
        aria-describedby={describedBy}
        className={buttonClasses("primary", RUN_BUTTON_CLASSES)}
      >
        {content}
      </Link>
    );
  }
  // Disabled while unavailable or not yet built; the API enforces access either way.
  return (
    <Button
      variant="primary"
      disabled
      aria-describedby={describedBy}
      className={RUN_BUTTON_CLASSES}
    >
      {content}
    </Button>
  );
}

/**
 * Starts the demonstration's investigation directly and opens it with the demonstration's tour.
 * The API still checks Demo Mode access and customer access.
 */
function LaunchDemonstrationRow({
  demonstration,
  launch,
  visit,
}: {
  demonstration: Demonstration;
  launch: DemoLaunch;
  visit: DemoPageVisit;
}) {
  const { starting, launchError, start } = useDemoLaunch(launch, visit);
  return (
    <DemonstrationLayout
      demonstration={demonstration}
      error={launchError}
      action={
        <Button
          variant="primary"
          disabled={starting}
          onClick={start}
          aria-describedby={`${titleId(demonstration)} ${ACCESS_NOTICE_ID}`}
          className={RUN_BUTTON_CLASSES}
        >
          {starting ? <Spinner /> : <CirclePlay aria-hidden="true" className="size-4" />}
          {starting ? "Starting demonstration…" : "Run demonstration"}
        </Button>
      }
    />
  );
}

function titleId(demonstration: Demonstration): string {
  return `demo-${demonstration.id}-title`;
}

function DemonstrationLayout({
  demonstration,
  action,
  error = null,
}: {
  demonstration: Demonstration;
  action: ReactNode;
  error?: string | null;
}) {
  const { title, description, icon: Icon } = demonstration;

  return (
    <li
      aria-labelledby={titleId(demonstration)}
      className="flex flex-col gap-4 rounded-lg border border-border bg-panel p-4 sm:flex-row sm:items-center sm:p-5"
    >
      <div className="flex min-w-0 flex-1 items-start gap-4 sm:items-center">
        <div className="flex size-10 shrink-0 items-center justify-center rounded-md bg-elevated">
          <Icon aria-hidden="true" className="size-5" />
        </div>
        <div className="min-w-0">
          <h2 id={titleId(demonstration)} className="text-base font-medium">
            {title}
          </h2>
          <p className="text-muted">{description}</p>
          {error && (
            <div role="alert" className="mt-2 flex items-start gap-2 text-danger">
              <CircleAlert aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}
        </div>
      </div>
      {action}
    </li>
  );
}

function DemonstrationRow({
  demonstration,
  access,
  visit,
}: {
  demonstration: Demonstration;
  access: DemoAccess;
  visit: DemoPageVisit;
}) {
  const available = access === "available";
  if (available && demonstration.launch) {
    return (
      <LaunchDemonstrationRow
        demonstration={demonstration}
        launch={demonstration.launch}
        visit={visit}
      />
    );
  }
  return (
    <DemonstrationLayout
      demonstration={demonstration}
      action={
        <RunDemonstration
          path={available ? demonstration.path : undefined}
          describedBy={`${titleId(demonstration)} ${ACCESS_NOTICE_ID}`}
        />
      }
    />
  );
}

/**
 * Landing page listing the platform demonstrations, with a notice of whether the engineer may run
 * them here. Demonstrations that exist can be run only while the API grants Demo Mode access.
 */
export default function DemoModePage() {
  const { access, retry } = useDemoAccess();
  // One observer for every demonstration started here: a router runs only one blocker.
  const visit = useDemoPageVisit(DEMO_MODE_PATH);

  return (
    <PageContainer>
      <PageHeader
        title="Demo mode"
        description="Explore key platform capabilities with prepared demonstrations that use real backend behavior and synthetic data."
        meta={
          <div className="flex flex-wrap items-center gap-3">
            <p id={ACCESS_NOTICE_ID} role="status" className="flex items-start gap-2 text-muted">
              <CircleAlert aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
              {ACCESS_NOTICES[access]}
            </p>
            {access === "error" && <Button onClick={retry}>Try again</Button>}
          </div>
        }
      />
      <ul aria-label="Demonstrations" className="flex flex-col gap-3">
        {DEMONSTRATIONS.map((demonstration) => (
          <DemonstrationRow
            key={demonstration.id}
            demonstration={demonstration}
            access={access}
            visit={visit}
          />
        ))}
      </ul>
    </PageContainer>
  );
}
