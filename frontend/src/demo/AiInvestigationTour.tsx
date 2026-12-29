import { useLocation } from "react-router";
import { GuidedTour } from "../components/GuidedTour";
import { useDemoAccess } from "./access";
import {
  aiInvestigationTourSteps,
  type AiInvestigationTourState,
} from "./aiInvestigationTourSteps";
import { AI_INVESTIGATION_TOUR, TOUR_SEARCH_PARAM } from "./scenarios";
import { useEndTour } from "./useEndTour";

/**
 * The AI investigation demonstration's guided tour over the investigation detail page, shown when
 * the URL asks for it and a fresh Demo Mode access check allows it. The URL only asks; it grants
 * nothing. Ending the tour removes only the tour parameter from the URL and never affects the
 * investigation.
 */
export function AiInvestigationTour(state: AiInvestigationTourState) {
  const { search } = useLocation();
  const { access } = useDemoAccess();
  const end = useEndTour();
  if (
    new URLSearchParams(search).get(TOUR_SEARCH_PARAM) !== AI_INVESTIGATION_TOUR ||
    access !== "available"
  ) {
    return null;
  }
  return (
    <GuidedTour label="AI investigation tour" steps={aiInvestigationTourSteps(state)} onEnd={end} />
  );
}
