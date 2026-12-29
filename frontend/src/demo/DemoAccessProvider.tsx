import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { useLocation } from "react-router";
import { isDemoModePath } from "../components/layout/navigation";
import { DemoAccessContext, fetchDemoAccess, type DemoAccess } from "./access";
import { TOUR_SEARCH_PARAM } from "./scenarios";

/**
 * Identifies the Demo Mode page being shown: a Demo Mode page, or another page asked to show a
 * Demo Mode tour, together with the tour requested. `null` for every other page. Requesting another
 * tour on the same page identifies another Demo Mode page, so an earlier grant is never reused.
 */
function demoPage(pathname: string, search: string): string | null {
  const tour = new URLSearchParams(search).get(TOUR_SEARCH_PARAM);
  if (tour !== null) {
    return `${pathname}?${new URLSearchParams({ [TOUR_SEARCH_PARAM]: tour })}`;
  }
  return isDemoModePath(pathname) ? pathname : null;
}

/**
 * Checks the engineer's Demo Mode access for the navigation, the Demo Mode pages, and Demo Mode
 * tours: once for the shell, again on opening each Demo Mode page or a page with a tour, so that a
 * granted or revoked role shows up, and on `retry`. While a check runs, the previous result is
 * cleared, so a tour is never shown on an earlier result.
 */
export function DemoAccessProvider({ children }: { children: ReactNode }) {
  const { pathname, search } = useLocation();
  const page = demoPage(pathname, search);
  const [access, setAccess] = useState<DemoAccess>("loading");
  const [attempt, setAttempt] = useState(0);
  const [previousPage, setPreviousPage] = useState(page);

  // Opening a Demo Mode page starts a new check; adjusting state during render avoids a stale frame.
  if (page !== previousPage) {
    setPreviousPage(page);
    if (page !== null) {
      setAccess("loading");
      setAttempt((value) => value + 1);
    }
  }

  useEffect(() => {
    const controller = new AbortController();
    fetchDemoAccess(controller.signal).then(
      (result) => {
        // A newer check may have started after this response arrived.
        if (!controller.signal.aborted) {
          setAccess(result);
        }
      },
      (error: unknown) => {
        if (!controller.signal.aborted) {
          console.error("Demo Mode access check failed", error);
          setAccess("error");
        }
      },
    );
    return () => controller.abort();
  }, [attempt]);

  const retry = useCallback(() => {
    setAccess("loading");
    setAttempt((value) => value + 1);
  }, []);

  const value = useMemo(() => ({ access, retry }), [access, retry]);
  return <DemoAccessContext.Provider value={value}>{children}</DemoAccessContext.Provider>;
}
