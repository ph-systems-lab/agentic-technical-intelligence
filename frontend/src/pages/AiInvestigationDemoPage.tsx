import { CircleAlert, CirclePlay } from "lucide-react";
import { LoadingState } from "../components/LoadingState";
import { PageContainer } from "../components/layout/PageContainer";
import { Button } from "../components/ui/button";
import { PageHeader } from "../components/ui/page-header";
import { Spinner } from "../components/ui/spinner";
import { useDemoAccess } from "../demo/access";
import { BackToDemoMode, DemoBreadcrumb, DemoUnavailable } from "../demo/DemoPageChrome";
import {
  AI_INVESTIGATION_DEMO_PATH,
  AI_INVESTIGATION_SCENARIO,
  AI_INVESTIGATION_TOUR,
} from "../demo/scenarios";
import { useDemoLaunch, useDemoPageVisit, type DemoLaunch } from "../demo/useDemoLaunch";

const AI_INVESTIGATION_LAUNCH: DemoLaunch = {
  pagePath: AI_INVESTIGATION_DEMO_PATH,
  scenario: AI_INVESTIGATION_SCENARIO,
  tour: AI_INVESTIGATION_TOUR,
};

function ScenarioIntroduction() {
  const { customerName, customerReference, problemDescription } = AI_INVESTIGATION_SCENARIO;
  return (
    <section
      aria-labelledby="scenario-heading"
      className="flex flex-col gap-4 rounded-lg border border-border bg-panel p-5"
    >
      <h2 id="scenario-heading" className="text-base font-semibold">
        Scenario
      </h2>
      <dl className="flex flex-col gap-4">
        <div className="flex flex-col gap-1">
          <dt className="text-muted">Customer</dt>
          <dd>
            {customerName} ({customerReference})
          </dd>
        </div>
        <div className="flex flex-col gap-1">
          <dt className="text-muted">Reported problem</dt>
          <dd className="whitespace-pre-wrap">{problemDescription}</dd>
        </div>
      </dl>
      <p className="text-muted">
        The investigation runs on the real worker, inference model, and diagnostic tools. Nothing is
        prepared in advance, so the evidence and diagnosis can differ between runs. With local
        inference, it can take several minutes.
      </p>
    </section>
  );
}

/**
 * Introduces the AI investigation demonstration and starts a real investigation of its prepared
 * customer problem through the standard investigation API, then opens the investigation.
 *
 * The page is shown only while the API grants Demo Mode access, and access is checked again just
 * before starting. The browser check is not a security boundary: the API still checks that the
 * engineer may access the customer when the investigation is created.
 */
export default function AiInvestigationDemoPage() {
  const { access, retry } = useDemoAccess();
  const visit = useDemoPageVisit(AI_INVESTIGATION_LAUNCH.pagePath);
  const { starting, launchError, start } = useDemoLaunch(AI_INVESTIGATION_LAUNCH, visit);

  return (
    <PageContainer>
      <PageHeader
        title="AI investigation"
        description="Start a real investigation of a prepared customer problem and follow the agent as it collects evidence and reaches a diagnosis."
        breadcrumb={<DemoBreadcrumb current="AI investigation" />}
      />
      {access === "loading" && (
        <LoadingState label="Checking whether demonstrations are available…" />
      )}
      {access !== "loading" && access !== "available" && (
        <DemoUnavailable access={access} onRetry={retry} />
      )}
      {access === "available" && (
        <div className="flex flex-col gap-6">
          <ScenarioIntroduction />
          {launchError && (
            <div role="alert" className="flex items-start gap-2 text-danger">
              <CircleAlert aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
              <span>{launchError}</span>
            </div>
          )}
          <div className="flex items-center justify-end gap-2">
            <BackToDemoMode />
            <Button variant="primary" disabled={starting} onClick={start}>
              {starting ? <Spinner /> : <CirclePlay aria-hidden="true" className="size-4" />}
              {starting ? "Starting investigation…" : "Start investigation"}
            </Button>
          </div>
        </div>
      )}
    </PageContainer>
  );
}
