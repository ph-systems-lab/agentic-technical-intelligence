import { useEffect } from "react";
import { useLocation } from "react-router";
import { GuidedTour } from "../components/GuidedTour";
import type { InvestigationActivity } from "../investigations/events";
import type { InvestigationStatus } from "../investigations/investigations";
import { useDemoAccess } from "./access";
import { SSE_REPLAY_SCENARIO, SSE_REPLAY_TOUR, TOUR_SEARCH_PARAM } from "./scenarios";
import { SseReplayStatus } from "./SseReplayStatus";
import { sseReplayTourSteps } from "./sseReplayTourSteps";
import { useDemoLaunch, useDemoPageVisit } from "./useDemoLaunch";
import { useEndTour } from "./useEndTour";
import { useSseReplay } from "./useSseReplay";

interface SseReplayDemoProps {
  investigationId: string;
  /** The most recent status known, from the stored investigation or its event stream. */
  status: InvestigationStatus;
  activity: InvestigationActivity;
  /** Closes the page's event stream; see `useInvestigationEvents`. */
  interrupt: () => void;
  /** Reopens the page's event stream after the evidence `after`. */
  resume: (after: string) => void;
  /**
   * Receives the evidence whose recovery was verified, for the page to mark, and an empty set
   * when there is none or the demonstration ends.
   */
  onRecovered: (evidenceIds: ReadonlySet<string>) => void;
}

const NONE: ReadonlySet<string> = new Set();

/**
 * Runs the demonstration on the page's stream and explains it in a guided tour. The demonstration
 * advances on its own, from the stream and the API; the tour's Next only moves between
 * explanations.
 */
function SseReplayRun(props: SseReplayDemoProps) {
  const { pathname } = useLocation();
  const { progress, finished, retry } = useSseReplay(props);
  const end = useEndTour();
  // A finished investigation cannot be interrupted again, so running again starts a new one, from
  // this page, as the Demo Mode page does.
  const visit = useDemoPageVisit(pathname);
  const { starting, launchError, start } = useDemoLaunch(
    { pagePath: pathname, scenario: SSE_REPLAY_SCENARIO, tour: SSE_REPLAY_TOUR },
    visit,
  );
  const recovered =
    progress.stage === "verified" && progress.outcome.kind === "recovered"
      ? progress.outcome.evidenceIds.join(" ")
      : "";
  const { onRecovered } = props;
  useEffect(() => {
    onRecovered(recovered ? new Set(recovered.split(" ")) : NONE);
    return () => onRecovered(NONE);
  }, [recovered, onRecovered]);
  const steps = sseReplayTourSteps({
    status: props.status,
    progress,
    connection: props.activity.connection,
    finished,
    retry,
    startNew: start,
    starting,
    launchError,
  });
  return (
    <GuidedTour
      label="SSE reconnection tour"
      steps={steps}
      onEnd={end}
      status={<SseReplayStatus progress={progress} connection={props.activity.connection} />}
    />
  );
}

/**
 * The SSE Reconnection demonstration over the investigation detail page, run when the URL asks for
 * it and a fresh Demo Mode access check allows it. The URL only asks; it grants nothing, and the
 * API answers the demonstration's questions only for the demo operator's own investigations.
 *
 * Only this browser's connection is interrupted; the investigation continues on the backend.
 * Skipping or dismissing the tour removes the tour parameter, which ends the demonstration and
 * restores an interrupted connection, which then recovers what it missed.
 */
export function SseReplayDemo(props: SseReplayDemoProps) {
  const { search } = useLocation();
  const { access } = useDemoAccess();
  if (
    new URLSearchParams(search).get(TOUR_SEARCH_PARAM) !== SSE_REPLAY_TOUR ||
    access !== "available"
  ) {
    return null;
  }
  return <SseReplayRun {...props} />;
}
