/** Positioning of the guided tour popover, kept apart from the component so it can be tested. */

export interface Rect {
  top: number;
  left: number;
  width: number;
  height: number;
}

export interface Size {
  width: number;
  height: number;
}

export interface Position {
  top: number;
  left: number;
}

/** Space kept between the popover and the viewport's edges. */
const VIEWPORT_MARGIN = 16;
/** Space between the popover and its target. */
const TARGET_GAP = 12;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(value, Math.max(min, max)));
}

/**
 * Places the popover next to its target, preferring the left, right, below, and above it, in that
 * order. A side is used only if the popover then lies entirely inside the viewport, which a target
 * scrolled partly or fully out of view can prevent. Without a target, or when no side fits, the
 * popover goes to the bottom right corner of the viewport. A popover taller than the viewport is
 * placed at its top; the popover then scrolls.
 *
 * @param target The target's viewport rectangle, or `null` when there is no visible target.
 * @param popover The popover's size.
 * @param viewport The viewport's size.
 * @returns The popover's top-left corner in viewport coordinates.
 */
export function placePopover(target: Rect | null, popover: Size, viewport: Size): Position {
  const maxLeft = viewport.width - popover.width - VIEWPORT_MARGIN;
  const maxTop = viewport.height - popover.height - VIEWPORT_MARGIN;
  const fits = ({ top, left }: Position) =>
    top >= VIEWPORT_MARGIN && top <= maxTop && left >= VIEWPORT_MARGIN && left <= maxLeft;
  if (target) {
    const beside = clamp(target.top, VIEWPORT_MARGIN, maxTop);
    const aligned = clamp(target.left, VIEWPORT_MARGIN, maxLeft);
    const candidates: Position[] = [
      { top: beside, left: target.left - TARGET_GAP - popover.width },
      { top: beside, left: target.left + target.width + TARGET_GAP },
      { top: target.top + target.height + TARGET_GAP, left: aligned },
      { top: target.top - TARGET_GAP - popover.height, left: aligned },
    ];
    const placed = candidates.find(fits);
    if (placed) {
      return placed;
    }
  }
  return {
    top: clamp(maxTop, VIEWPORT_MARGIN, maxTop),
    left: clamp(maxLeft, VIEWPORT_MARGIN, maxLeft),
  };
}
