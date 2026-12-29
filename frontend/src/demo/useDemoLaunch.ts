import { useCallback, useEffect, useEffectEvent, useRef, useState, type RefObject } from "react";
import { useBlocker, useNavigate, type BlockerFunction } from "react-router";
import {
  createInvestigation,
  investigationPath,
  type CreatedInvestigation,
} from "../investigations/investigations";
import { ApiError } from "../lib/api";
import { useSession } from "../session/session";
import { fetchDemoAccess, useDemoAccess, type DemoAccess } from "./access";
import { TOUR_SEARCH_PARAM, type DemoScenario } from "./scenarios";

/** A demonstration that starts a real investigation and opens it with a tour. */
export interface DemoLaunch {
  /** The page that starts the demonstration; leaving it abandons opening the investigation. */
  pagePath: string;
  scenario: DemoScenario;
  /** Value of the `tour` query parameter the investigation is opened with; unique per demo. */
  tour: string;
}

/**
 * Each demonstration's investigation while it is being created, keyed by tour and shared by every
 * visit to its page, so leaving and returning meanwhile cannot create a second one. The request is
 * never cancelled once sent, because the investigation may already exist.
 */
const pendingLaunches = new Map<string, Promise<CreatedInvestigation>>();

function launchInvestigation(demo: DemoLaunch, csrfToken: string): Promise<CreatedInvestigation> {
  let pending = pendingLaunches.get(demo.tour);
  if (!pending) {
    const { customerReference, problemDescription } = demo.scenario;
    pending = createInvestigation(
      { customer_reference: customerReference, problem_description: problemDescription },
      csrfToken,
    ).finally(() => {
      pendingLaunches.delete(demo.tour);
    });
    pendingLaunches.set(demo.tour, pending);
  }
  return pending;
}

/** Returns the path that opens an investigation with a Demo Mode tour. */
export function tourPath(id: string, tour: string): string {
  return `${investigationPath(id)}?${new URLSearchParams({ [TOUR_SEARCH_PARAM]: tour })}`;
}

/**
 * Explains why the investigation could not be started, or `null` when nothing should be shown.
 *
 * A `403` is not assumed to mean a missing customer assignment: the API also answers `403` for an
 * invalid CSRF token, for example.
 */
function launchErrorMessage(error: unknown): string | null {
  if (!(error instanceof ApiError)) {
    return "The investigation could not be started. Check your connection and try again.";
  }
  switch (error.status) {
    case 401:
      // The session has ended, which sends the engineer to the login page.
      return null;
    case 403:
      return (
        "The API denied starting the investigation. Your account may not have access to the " +
        "demo customer, or your session may have changed. Reload the page and try again."
      );
    default:
      return "The investigation could not be started. Try again in a moment.";
  }
}

/** Whether the engineer is on a demonstration's page; see `useDemoPageVisit`. */
export interface DemoPageVisit {
  /**
   * True while the page is shown, false once a navigation away begins, even if React keeps showing
   * the page while the destination loads, and true again on returning, even to this same,
   * still-mounted page.
   */
  onPage: RefObject<boolean>;
  /**
   * Counts the navigations away. An access check started before one is abandoned: it submits
   * nothing, even if the engineer has come back meanwhile.
   */
  departures: RefObject<number>;
}

/**
 * Observes navigation away from the page at `pagePath`, for every demonstration started there.
 *
 * A router runs only one navigation blocker, the last registered, so a page calls this once and
 * passes the result to each of its `useDemoLaunch` calls. The navigation itself is never blocked.
 */
export function useDemoPageVisit(pagePath: string): DemoPageVisit {
  const onPage = useRef(false);
  const departures = useRef(0);
  const observeNavigation = useCallback<BlockerFunction>(
    ({ nextLocation }) => {
      const staying = nextLocation.pathname === pagePath;
      if (onPage.current && !staying) {
        departures.current += 1;
      }
      onPage.current = staying;
      return false;
    },
    [pagePath],
  );
  useBlocker(observeNavigation);
  useEffect(() => {
    onPage.current = true;
    return () => {
      onPage.current = false;
    };
  }, []);
  return { onPage, departures };
}

/**
 * Starts a demonstration's investigation through the standard investigation API and opens it with
 * the demonstration's tour.
 *
 * Demo Mode access is checked again just before starting; the check is not a security boundary,
 * because the API still checks customer access when the investigation is created. While a start is
 * pending, no second one is submitted, even after leaving the page and returning. A late response
 * never overrides a navigation elsewhere, and a start abandoned by leaving submits nothing.
 *
 * Must be used on `demo.pagePath`, by one component at a time.
 *
 * @param demo The demonstration to start.
 * @param visit The page's `useDemoPageVisit` result, shared by every demonstration started there.
 * @returns Whether a start is in progress, why the last one failed, and `start`.
 */
export function useDemoLaunch(demo: DemoLaunch, { onPage, departures }: DemoPageVisit) {
  const { retry } = useDemoAccess();
  const { state } = useSession();
  const navigate = useNavigate();
  // The launch in progress when the page was opened, read once so that rendering and subscribing
  // see the same one even if it settles in between.
  const [returningLaunch] = useState(() => pendingLaunches.get(demo.tour) ?? null);
  const [starting, setStarting] = useState(returningLaunch !== null);
  const [launchError, setLaunchError] = useState<string | null>(null);
  // Whether this launch's component is mounted. The page observer is shared, so it stays true when
  // only this component goes away, for example when its row is replaced after an access change.
  const mounted = useRef(false);
  /** Whether a start may still open its investigation: the engineer is here, and so is this launch. */
  const present = () => onPage.current && mounted.current;

  function fail(error: unknown) {
    setStarting(false);
    const message = launchErrorMessage(error);
    if (message) {
      console.error("Starting a demonstration investigation failed", demo.tour, error);
      setLaunchError(message);
    }
  }

  /**
   * Opens the created investigation if the engineer is still here; a late response never
   * overrides a navigation elsewhere. Otherwise Start becomes usable again for a later return.
   */
  function opened(created: CreatedInvestigation) {
    if (present()) {
      navigate(tourPath(created.id, demo.tour));
    } else {
      setStarting(false);
    }
  }

  // Returning while an investigation is still being created follows it instead of offering
  // another start. Every launch settles, so Start never stays disabled.
  const openedOnReturn = useEffectEvent(opened);
  const failedOnReturn = useEffectEvent(fail);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  useEffect(() => {
    // Ignored once cleaned up, so a subscription repeated by StrictMode acts only once.
    let subscribed = true;
    returningLaunch?.then(
      (created) => subscribed && openedOnReturn(created),
      (error: unknown) => subscribed && failedOnReturn(error),
    );
    return () => {
      subscribed = false;
    };
  }, [returningLaunch]);

  async function start() {
    // A click while a navigation away is pending, with this page still shown, starts nothing.
    if (
      !present() ||
      starting ||
      pendingLaunches.has(demo.tour) ||
      state.status !== "authenticated"
    ) {
      return;
    }
    const csrfToken = state.session.csrf_token;
    const departure = departures.current;
    setStarting(true);
    setLaunchError(null);
    let access: DemoAccess;
    try {
      // Demo Mode access may have been revoked since the page was opened.
      access = await fetchDemoAccess();
    } catch (error) {
      fail(error);
      return;
    }
    if (!present() || departures.current !== departure) {
      // Abandoned by leaving: submit nothing, and leave Start usable for a return.
      setStarting(false);
      return;
    }
    if (access !== "available") {
      setStarting(false);
      retry();
      return;
    }
    try {
      opened(await launchInvestigation(demo, csrfToken));
    } catch (error) {
      fail(error);
    }
  }

  return { starting, launchError, start };
}
