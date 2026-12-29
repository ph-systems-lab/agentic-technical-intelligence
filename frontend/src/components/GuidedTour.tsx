import { Sparkles, X } from "lucide-react";
import {
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
  type RefObject,
} from "react";
import { createPortal } from "react-dom";
import { placePopover, type Position, type Rect } from "./tourPosition";
import { Button } from "./ui/button";
import { Spinner } from "./ui/spinner";

/**
 * One step of a guided tour. The caller derives `ready` from actual application state, for
 * example "evidence has arrived", on every render; the tour never assumes how long that takes.
 */
export interface TourStep {
  /** Stable identifier, unique within the tour. */
  id: string;
  /** Value of the `data-tour` attribute of the element to highlight. */
  target: string;
  title: string;
  /** Shown once the step is ready. */
  content: ReactNode;
  /** Whether what the step explains exists yet. */
  ready: boolean;
  /** Shown while the step is not ready. */
  waiting: ReactNode;
  /** An extra action shown beside Next or Finish once ready, such as a link elsewhere. */
  action?: ReactNode;
}

/** How a tour ended: the last step was finished, the tour was skipped, or it was dismissed. */
export type TourEndReason = "finished" | "skipped" | "dismissed";

interface GuidedTourProps {
  /** Accessible name of the tour, such as "AI investigation tour". */
  label: string;
  steps: readonly TourStep[];
  /** Called once when the tour ends; the tour has already removed itself. */
  onEnd: (reason: TourEndReason) => void;
  /**
   * Live status shown in every step's popover, below the step's content and above its controls.
   * It belongs to the tour, not to a step, so it stays the same while the engineer moves between
   * steps.
   */
  status?: ReactNode;
}

/** Space between the highlight outline and its target. */
const HIGHLIGHT_PADDING = 4;

function isVisible(element: Element): boolean {
  if (typeof element.checkVisibility === "function") {
    return element.checkVisibility();
  }
  return element.getClientRects().length > 0;
}

/**
 * Returns the first visible element marked `data-tour={target}`. A page may render the same target
 * twice, for example once per layout, and show only one.
 */
function findTarget(target: string): Element | null {
  const candidates = document.querySelectorAll(`[data-tour="${CSS.escape(target)}"]`);
  return Array.from(candidates).find(isVisible) ?? null;
}

interface Layout {
  highlight: Rect | null;
  position: Position;
}

function sameLayout(a: Layout | null, b: Layout): boolean {
  const sameRect = (x: Rect | null, y: Rect | null) =>
    x === y ||
    (x !== null &&
      y !== null &&
      x.top === y.top &&
      x.left === y.left &&
      x.width === y.width &&
      x.height === y.height);
  return (
    a !== null &&
    sameRect(a.highlight, b.highlight) &&
    a.position.top === b.position.top &&
    a.position.left === b.position.left
  );
}

/**
 * Follows the step's target and keeps the popover beside it while the page scrolls, resizes, or
 * changes, for example when the target appears, hides, or moves. The target is scrolled into view
 * once per step, when it is first found. Every listener is removed when the step changes or the
 * tour ends.
 */
function useTourLayout(target: string, popoverRef: RefObject<HTMLElement | null>) {
  const [layout, setLayout] = useState<Layout | null>(null);

  useLayoutEffect(() => {
    let frame = 0;
    let scrolled = false;

    function measure() {
      frame = 0;
      const popover = popoverRef.current;
      if (!popover) {
        return;
      }
      const element = findTarget(target);
      if (element && !scrolled) {
        scrolled = true;
        element.scrollIntoView?.({ block: "nearest", inline: "nearest" });
      }
      const rect = element?.getBoundingClientRect() ?? null;
      const highlight = rect && {
        top: rect.top,
        left: rect.left,
        width: rect.width,
        height: rect.height,
      };
      const next: Layout = {
        highlight,
        position: placePopover(
          highlight,
          { width: popover.offsetWidth, height: popover.offsetHeight },
          { width: window.innerWidth, height: window.innerHeight },
        ),
      };
      setLayout((current) => (sameLayout(current, next) ? current : next));
    }

    function schedule() {
      if (!frame) {
        frame = requestAnimationFrame(measure);
      }
    }

    measure();
    window.addEventListener("resize", schedule);
    // Captured, so scrolling inside any container also moves the popover.
    window.addEventListener("scroll", schedule, { capture: true, passive: true });
    const mutations = new MutationObserver((records) => {
      // The tour's own updates do not move the target.
      if (!records.every((record) => popoverRef.current?.contains(record.target))) {
        schedule();
      }
    });
    mutations.observe(document.body, {
      subtree: true,
      childList: true,
      attributes: true,
      attributeFilter: ["class", "hidden", "open", "data-tour"],
    });
    const resizes = typeof ResizeObserver === "function" ? new ResizeObserver(schedule) : null;
    if (popoverRef.current) {
      resizes?.observe(popoverRef.current);
    }

    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("resize", schedule);
      window.removeEventListener("scroll", schedule, { capture: true });
      mutations.disconnect();
      resizes?.disconnect();
    };
  }, [target, popoverRef]);

  return layout;
}

interface StepPopoverProps {
  label: string;
  step: TourStep;
  number: number;
  count: number;
  onNext: () => void;
  onEnd: (reason: TourEndReason) => void;
  status?: ReactNode;
}

function StepPopover({ label, step, number, count, onNext, onEnd, status }: StepPopoverProps) {
  const popoverRef = useRef<HTMLElement>(null);
  const layout = useTourLayout(step.target, popoverRef);
  const last = number === count;
  const bodyId = `tour-${step.id}-body`;

  // Whether Next has the keyboard focus, recorded from its own focus events before any update:
  // Chromium blurs a button as soon as it is disabled, so the focus cannot be read afterwards.
  const nextFocused = useRef(false);

  // A disabled Next cannot keep the focus, for example after moving to a step that is still
  // waiting. The focus then moves to the popover instead of being lost. Focus the engineer has
  // since moved elsewhere on the page is never taken.
  useLayoutEffect(() => {
    const popover = popoverRef.current;
    const active = document.activeElement;
    const lost = active === null || active === document.body || popover?.contains(active);
    if (!step.ready && nextFocused.current && lost) {
      nextFocused.current = false;
      popover?.focus({ preventScroll: true });
    }
  }, [step.id, step.ready]);

  return (
    <>
      {layout?.highlight && (
        // Outlines the target without covering it, so it stays usable.
        <div
          aria-hidden="true"
          data-testid="tour-highlight"
          className="pointer-events-none fixed z-40 rounded-lg border-2 border-guide ring-4 ring-guide/25"
          style={{
            top: layout.highlight.top - HIGHLIGHT_PADDING,
            left: layout.highlight.left - HIGHLIGHT_PADDING,
            width: layout.highlight.width + 2 * HIGHLIGHT_PADDING,
            height: layout.highlight.height + 2 * HIGHLIGHT_PADDING,
          }}
        />
      )}
      {/* Non-modal: the page stays usable, and focus stays where the engineer left it. */}
      <section
        ref={popoverRef}
        role="dialog"
        aria-modal="false"
        aria-label={`${label}: ${step.title}`}
        aria-describedby={bodyId}
        tabIndex={-1}
        className="fixed z-50 flex max-h-[calc(100dvh-2rem)] w-[22.5rem] max-w-[calc(100vw-2rem)] flex-col gap-4 overflow-y-auto rounded-lg border-2 border-guide bg-guide-surface p-5 shadow-xl focus-visible:outline-guide"
        style={layout?.position ?? { visibility: "hidden" }}
      >
        <div className="flex items-start gap-3">
          <Sparkles aria-hidden="true" className="mt-0.5 size-5 shrink-0 text-guide" />
          <h2 className="min-w-0 flex-1 text-base font-semibold">{step.title}</h2>
          <Button
            variant="ghost"
            aria-label="Close tour"
            onClick={() => onEnd("dismissed")}
            className="-mt-1 -mr-2 size-8 px-0"
          >
            <X aria-hidden="true" className="size-4" />
          </Button>
        </div>
        <div id={bodyId} className="flex flex-col gap-3">
          {step.ready ? (
            <div>{step.content}</div>
          ) : (
            <div className="flex items-start gap-2 text-muted">
              <Spinner className="mt-0.5 shrink-0" />
              <div>{step.waiting}</div>
            </div>
          )}
        </div>
        {status}
        <div className="flex flex-wrap items-center justify-end gap-2">
          <p className="mr-auto text-muted">
            {number} of {count}
          </p>
          {!last && (
            <Button variant="ghost" onClick={() => onEnd("skipped")}>
              Skip tour
            </Button>
          )}
          {step.ready && step.action}
          <Button
            variant="primary"
            disabled={!step.ready}
            onFocus={() => (nextFocused.current = true)}
            onBlur={(event) => {
              // A blur caused by disabling Next is handled above.
              if (!event.currentTarget.disabled) {
                nextFocused.current = false;
              }
            }}
            onClick={last ? () => onEnd("finished") : onNext}
            className="bg-guide-strong not-disabled:hover:bg-guide-strong-hover"
          >
            {last ? "Finish" : "Next"}
          </Button>
        </div>
      </section>
    </>
  );
}

/**
 * A small guided tour for Demo Mode: one non-modal popover at a time, beside a highlighted page
 * element, with a step indicator, Next, Skip tour, and a close button; Escape also closes it.
 *
 * The tour only explains the page. It never takes the focus from the page, blocks it, or changes application
 * state, and it moves to the next step only when the engineer chooses Next, which is available
 * once the current step is ready. A step whose target is missing or hidden still shows its
 * popover, without a highlight, in a corner of the viewport.
 */
export function GuidedTour({ label, steps, onEnd, status }: GuidedTourProps) {
  const [index, setIndex] = useState(0);
  const [ended, setEnded] = useState(false);
  const number = Math.min(index, steps.length - 1) + 1;
  const step = steps[number - 1];
  const active = !ended && step !== undefined;

  function end(reason: TourEndReason) {
    setEnded(true);
    onEnd(reason);
  }

  const dismiss = useEffectEvent(() => end("dismissed"));

  useEffect(() => {
    if (!active) {
      return;
    }
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape" && !event.defaultPrevented && !event.isComposing) {
        dismiss();
      }
    }
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [active]);

  if (!active) {
    return null;
  }
  return createPortal(
    <>
      <p role="status" className="sr-only">
        {`${label}, step ${number} of ${steps.length}: ${step.title}`}
        {step.ready ? "" : ". Waiting."}
      </p>
      {/* Kept across steps, so the focused control stays focused. */}
      <StepPopover
        label={label}
        step={step}
        number={number}
        count={steps.length}
        onNext={() => setIndex(number)}
        onEnd={end}
        status={status}
      />
    </>,
    document.body,
  );
}
