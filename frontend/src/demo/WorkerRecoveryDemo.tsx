import { useLocation } from "react-router";
import { GuidedTour } from "../components/GuidedTour";
import {
  isToolEvidence,
  type EvidenceReference,
  type InvestigationStatus,
} from "../investigations/investigations";
import { useDemoAccess } from "./access";
import { TOUR_SEARCH_PARAM, WORKER_RECOVERY_TOUR } from "./scenarios";
import { useEndTour } from "./useEndTour";
import { useWorkerRecovery } from "./useWorkerRecovery";
import { WorkerRecoveryStatus } from "./WorkerRecoveryStatus";
import { workerRecoveryTourSteps } from "./workerRecoveryTourSteps";

interface WorkerRecoveryRunProps {
  investigationId: string;
  /** The most recent status known, from the stored investigation or its event stream. */
  status: InvestigationStatus;
  /** Whether the event stream has reported an observed result of a diagnostic tool. */
  observedToolResult: boolean;
}

interface WorkerRecoveryDemoProps {
  investigationId: string;
  /** The most recent status known, from the stored investigation or its event stream. */
  status: InvestigationStatus;
  /** The stored evidence the event stream has reported. */
  evidence: readonly EvidenceReference[];
}

/**
 * Runs the recovery and explains it in a guided tour. The recovery advances on its own, from the
 * API's state; the tour's Next only moves between explanations.
 */
function WorkerRecoveryRun(props: WorkerRecoveryRunProps) {
  const { progress, recovery, retry } = useWorkerRecovery(props);
  const end = useEndTour();
  const steps = workerRecoveryTourSteps({
    status: props.status,
    observedToolResult: props.observedToolResult,
    progress,
    recovery,
    retry,
  });
  return (
    <GuidedTour
      label="Worker recovery tour"
      steps={steps}
      onEnd={end}
      status={<WorkerRecoveryStatus progress={progress} recovery={recovery} />}
    />
  );
}

/**
 * The Worker Recovery demonstration over the investigation detail page, run when the URL asks for
 * it and a fresh Demo Mode access check allows it. The URL only asks; it grants nothing, and the API
 * accepts interruptions only of the demo operator's own investigations.
 *
 * Skipping or dismissing the tour removes the tour parameter, which stops following the recovery
 * and, before the processing point, requesting it. It never affects the investigation, and an
 * interruption already requested still runs its course on the backend.
 */
export function WorkerRecoveryDemo({ investigationId, status, evidence }: WorkerRecoveryDemoProps) {
  const { search } = useLocation();
  const { access } = useDemoAccess();
  if (
    new URLSearchParams(search).get(TOUR_SEARCH_PARAM) !== WORKER_RECOVERY_TOUR ||
    access !== "available"
  ) {
    return null;
  }
  // Only an observed tool result qualifies: the customer verification that older workflows
  // recorded is not a tool's result, and an unavailable tool observed nothing. A lookup that
  // matched no records is still an observation. Any stored result counts, whatever the order of the
  // tools.
  const observedToolResult = evidence.some(
    (item) => isToolEvidence(item.source) && item.outcome === "observed",
  );
  return (
    <WorkerRecoveryRun
      investigationId={investigationId}
      status={status}
      observedToolResult={observedToolResult}
    />
  );
}
