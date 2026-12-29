import { useLocation, useNavigate } from "react-router";
import { stateKeepingEvidenceFocus } from "../investigations/evidence";
import { TOUR_SEARCH_PARAM } from "./scenarios";

/**
 * Returns a function that ends a Demo Mode tour by removing only the tour parameter from the URL.
 * It keeps the selected tab and does not repeat a request to open linked evidence, so ending a tour
 * never affects the page or the investigation.
 */
export function useEndTour(): () => void {
  const location = useLocation();
  const navigate = useNavigate();
  return () => {
    const params = new URLSearchParams(location.search);
    params.delete(TOUR_SEARCH_PARAM);
    const search = params.toString();
    navigate(
      { pathname: location.pathname, search: search ? `?${search}` : "", hash: location.hash },
      { replace: true, state: stateKeepingEvidenceFocus(location) },
    );
  };
}
