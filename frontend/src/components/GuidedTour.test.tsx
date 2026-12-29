import { act, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GuidedTour, type TourStep } from "./GuidedTour";
import { placePopover } from "./tourPosition";

const VIEWPORT = { width: 1280, height: 800 };
const POPOVER = { width: 360, height: 200 };

describe("placePopover", () => {
  it("prefers the left of the target", () => {
    const target = { top: 100, left: 900, width: 320, height: 600 };
    expect(placePopover(target, POPOVER, VIEWPORT)).toEqual({ top: 100, left: 528 });
  });

  it("uses the right when the left has no room", () => {
    const target = { top: 50, left: 100, width: 200, height: 40 };
    expect(placePopover(target, POPOVER, VIEWPORT)).toEqual({ top: 50, left: 312 });
  });

  it("goes below a target spanning the width", () => {
    const target = { top: 100, left: 16, width: 1248, height: 40 };
    expect(placePopover(target, POPOVER, VIEWPORT)).toEqual({ top: 152, left: 16 });
  });

  it("goes above a wide target near the bottom", () => {
    const target = { top: 700, left: 16, width: 1248, height: 60 };
    expect(placePopover(target, POPOVER, VIEWPORT)).toEqual({ top: 488, left: 16 });
  });

  it("keeps the popover inside the viewport beside a target that scrolled away", () => {
    const target = { top: -400, left: 900, width: 320, height: 200 };
    expect(placePopover(target, POPOVER, VIEWPORT)).toEqual({ top: 16, left: 528 });
  });

  it("uses the bottom right corner without a target", () => {
    expect(placePopover(null, POPOVER, VIEWPORT)).toEqual({ top: 584, left: 904 });
  });

  it("stays inside a phone-sized viewport when no side has room", () => {
    const phone = { width: 375, height: 667 };
    const popover = { width: 343, height: 220 };
    const target = { top: 0, left: 0, width: 375, height: 667 };
    expect(placePopover(target, popover, phone)).toEqual({ top: 431, left: 16 });
  });
});

describe("placePopover keeps the popover inside the viewport", () => {
  function expectInside(position: { top: number; left: number }, popover = POPOVER) {
    expect(position.top).toBeGreaterThanOrEqual(16);
    expect(position.left).toBeGreaterThanOrEqual(16);
    expect(position.top + popover.height).toBeLessThanOrEqual(VIEWPORT.height - 16);
    expect(position.left + popover.width).toBeLessThanOrEqual(VIEWPORT.width - 16);
  }

  it("for a wide target scrolled above the viewport", () => {
    expectInside(placePopover({ top: -500, left: 16, width: 1248, height: 40 }, POPOVER, VIEWPORT));
  });

  it("for a wide target scrolled below the viewport", () => {
    expectInside(placePopover({ top: 1500, left: 16, width: 1248, height: 40 }, POPOVER, VIEWPORT));
  });

  it("at the top for a popover taller than the viewport, which then scrolls", () => {
    const tall = { width: 360, height: 900 };
    const target = { top: 100, left: 900, width: 320, height: 200 };
    expect(placePopover(target, tall, VIEWPORT).top).toBe(16);
  });
});

function steps(overrides: Partial<Record<string, Partial<TourStep>>> = {}): TourStep[] {
  const base: TourStep[] = [
    {
      id: "first",
      target: "first",
      title: "First step",
      content: "First content",
      ready: true,
      waiting: "Waiting for the first",
    },
    {
      id: "second",
      target: "second",
      title: "Second step",
      content: "Second content",
      ready: true,
      waiting: "Waiting for the second",
    },
    {
      id: "third",
      target: "third",
      title: "Third step",
      content: "Third content",
      ready: true,
      waiting: "Waiting for the third",
      action: <a href="/demo">Back to Demo mode</a>,
    },
  ];
  return base.map((step) => ({ ...step, ...overrides[step.id] }));
}

function popover() {
  return screen.getByRole("dialog");
}

/**
 * Emulates Chromium, which blurs a focused button as soon as it is disabled. jsdom keeps the focus
 * on it, so it alone cannot show whether the focus is kept.
 */
function blurButtonsWhenDisabled() {
  const setAttribute = Element.prototype.setAttribute;
  vi.spyOn(Element.prototype, "setAttribute").mockImplementation(function (
    this: Element,
    name: string,
    value: string,
  ) {
    setAttribute.call(this, name, value);
    if (name === "disabled" && this instanceof HTMLElement && this === document.activeElement) {
      this.blur();
    }
  });
}

/** A page with the tour's targets and a button that must stay usable during the tour. */
function Page({ tourSteps, onEnd }: { tourSteps: TourStep[]; onEnd: () => void }) {
  const [clicks, setClicks] = useState(0);
  return (
    <main>
      <button data-tour="first" onClick={() => setClicks((value) => value + 1)}>
        Target clicked {clicks} times
      </button>
      <div data-tour="second" hidden>
        Hidden layout
      </div>
      <div data-tour="second">Visible layout</div>
      <GuidedTour label="Example tour" steps={tourSteps} onEnd={onEnd} />
    </main>
  );
}

describe("GuidedTour", () => {
  beforeEach(() => {
    // jsdom implements no layout; treat elements as visible unless they are inside `hidden`.
    Element.prototype.checkVisibility = function (this: Element) {
      return this.closest("[hidden]") === null;
    };
  });

  afterEach(() => {
    delete (Element.prototype as Partial<Element>).checkVisibility;
    vi.restoreAllMocks();
  });

  it("shows the first step as a non-modal popover without taking focus", async () => {
    const { rerender } = render(<button>Focused before</button>);
    screen.getByRole("button", { name: "Focused before" }).focus();

    rerender(
      <>
        <button>Focused before</button>
        <Page tourSteps={steps()} onEnd={() => {}} />
      </>,
    );

    const dialog = await screen.findByRole("dialog", { name: "Example tour: First step" });
    expect(dialog).toHaveAttribute("aria-modal", "false");
    expect(dialog).toHaveAccessibleDescription("First content");
    expect(within(dialog).getByText("1 of 3")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Focused before" })).toHaveFocus();
    expect(screen.getByRole("status")).toHaveTextContent("Example tour, step 1 of 3: First step");
  });

  it("highlights the target and leaves it usable", async () => {
    render(<Page tourSteps={steps()} onEnd={() => {}} />);

    const highlight = screen.getByTestId("tour-highlight");
    expect(highlight).toHaveClass("pointer-events-none");
    expect(highlight).toHaveAttribute("aria-hidden", "true");
    await userEvent.click(screen.getByRole("button", { name: /Target clicked/ }));

    expect(screen.getByRole("button", { name: "Target clicked 1 times" })).toBeInTheDocument();
    expect(popover()).toBeInTheDocument();
  });

  it("highlights the visible one of several targets", async () => {
    const hidden = vi.fn(() => new DOMRect(0, 0, 10, 10));
    const visible = vi.fn(() => new DOMRect(900, 100, 300, 200));
    render(<Page tourSteps={steps()} onEnd={() => {}} />);
    screen.getByText("Hidden layout").getBoundingClientRect = hidden;
    screen.getByText("Visible layout").getBoundingClientRect = visible;

    await userEvent.click(screen.getByRole("button", { name: "Next" }));

    expect(visible).toHaveBeenCalled();
    expect(hidden).not.toHaveBeenCalled();
    expect(screen.getByTestId("tour-highlight")).toHaveStyle({ top: "96px", left: "896px" });
  });

  it("shows a step without a highlight when its target is missing or hidden", async () => {
    render(<Page tourSteps={steps({ first: { target: "missing" } })} onEnd={() => {}} />);

    expect(popover()).toHaveAccessibleDescription("First content");
    expect(screen.queryByTestId("tour-highlight")).not.toBeInTheDocument();
  });

  it("highlights a target once it appears", async () => {
    const { rerender } = render(
      <main>
        <GuidedTour label="Example tour" steps={steps()} onEnd={() => {}} />
      </main>,
    );
    expect(screen.queryByTestId("tour-highlight")).not.toBeInTheDocument();

    rerender(
      <main>
        <div data-tour="first">Arrived</div>
        <GuidedTour label="Example tour" steps={steps()} onEnd={() => {}} />
      </main>,
    );

    expect(await screen.findByTestId("tour-highlight")).toBeInTheDocument();
  });

  it("moves through the steps only when Next is chosen and finishes on the last", async () => {
    const onEnd = vi.fn();
    render(<Page tourSteps={steps()} onEnd={onEnd} />);

    await userEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(popover()).toHaveAccessibleName("Example tour: Second step");
    expect(within(popover()).getByText("2 of 3")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Next" }));

    expect(popover()).toHaveAccessibleName("Example tour: Third step");
    // The action sits in the bottom row with Finish, after the step indicator.
    const actions = screen.getByRole("button", { name: "Finish" }).parentElement!;
    expect(actions).toContainElement(screen.getByRole("link", { name: "Back to Demo mode" }));
    expect(actions.firstElementChild).toHaveTextContent("3 of 3");
    expect(screen.queryByRole("button", { name: "Skip tour" })).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Finish" }));

    expect(onEnd).toHaveBeenCalledExactlyOnceWith("finished");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("waits for a step to be ready, then shows it without advancing on its own", async () => {
    vi.useFakeTimers();
    try {
      const waiting = steps({ first: { ready: false } });
      const { rerender } = render(<Page tourSteps={waiting} onEnd={() => {}} />);

      expect(popover()).toHaveAccessibleDescription("Waiting for the first");
      expect(screen.getByRole("button", { name: "Next" })).toBeDisabled();
      expect(screen.getByRole("button", { name: "Skip tour" })).toBeEnabled();
      expect(screen.getByRole("status")).toHaveTextContent("step 1 of 3: First step. Waiting.");
      act(() => vi.advanceTimersByTime(10 * 60_000));
      expect(popover()).toHaveAccessibleDescription("Waiting for the first");

      rerender(<Page tourSteps={steps()} onEnd={() => {}} />);
      act(() => vi.advanceTimersByTime(10 * 60_000));

      expect(popover()).toHaveAccessibleDescription("First content");
      expect(screen.getByRole("button", { name: "Next" })).toBeEnabled();
      expect(within(popover()).getByText("1 of 3")).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("shows a step's action only once it is ready", async () => {
    const onEnd = vi.fn();
    const { rerender } = render(<Page tourSteps={steps()} onEnd={onEnd} />);
    await userEvent.click(screen.getByRole("button", { name: "Next" }));
    await userEvent.click(screen.getByRole("button", { name: "Next" }));

    rerender(<Page tourSteps={steps({ third: { ready: false } })} onEnd={onEnd} />);

    expect(screen.queryByRole("link", { name: "Back to Demo mode" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Finish" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Close tour" })).toBeEnabled();
  });

  it.each([
    ["Skip tour", "skipped"],
    ["Close tour", "dismissed"],
  ])("ends with %s", async (name, reason) => {
    const onEnd = vi.fn();
    render(<Page tourSteps={steps()} onEnd={onEnd} />);

    await userEvent.click(screen.getByRole("button", { name }));

    expect(onEnd).toHaveBeenCalledExactlyOnceWith(reason);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(screen.queryByTestId("tour-highlight")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Target clicked/ })).toBeInTheDocument();
  });

  it("can scroll its content when the viewport is too short", () => {
    render(<Page tourSteps={steps()} onEnd={() => {}} />);

    expect(popover()).toHaveClass("overflow-y-auto");
    expect(popover().className).toMatch(/max-h-/);
  });

  it("keeps the keyboard focus on Next when moving to a ready step", async () => {
    render(<Page tourSteps={steps()} onEnd={() => {}} />);
    act(() => screen.getByRole("button", { name: "Next" }).focus());

    await userEvent.keyboard("{Enter}");

    expect(popover()).toHaveAccessibleName("Example tour: Second step");
    expect(screen.getByRole("button", { name: "Next" })).toHaveFocus();
  });

  it("moves the keyboard focus to the popover when Next is disabled while waiting", async () => {
    const onEnd = vi.fn();
    render(<Page tourSteps={steps({ second: { ready: false } })} onEnd={onEnd} />);
    act(() => screen.getByRole("button", { name: "Next" }).focus());

    await userEvent.keyboard("{Enter}");

    expect(popover()).toHaveAccessibleName("Example tour: Second step");
    expect(screen.getByRole("button", { name: "Next" })).toBeDisabled();
    expect(popover()).toHaveFocus();
    await userEvent.tab();
    expect(screen.getByRole("button", { name: "Close tour" })).toHaveFocus();
    await userEvent.keyboard("{Escape}");
    expect(onEnd).toHaveBeenCalledExactlyOnceWith("dismissed");
  });

  it.each([
    ["Next is chosen", "keyboard"],
    ["the step stops being ready", "readiness"],
  ])(
    "moves the focus to the popover when Chromium blurs a disabled Next after %s",
    async (_case, how) => {
      blurButtonsWhenDisabled();
      const waitingSecond = steps({ second: { ready: false } });
      const { rerender } = render(<Page tourSteps={waitingSecond} onEnd={() => {}} />);
      if (how === "keyboard") {
        act(() => screen.getByRole("button", { name: "Next" }).focus());
        await userEvent.keyboard("{Enter}");
      } else {
        await userEvent.click(screen.getByRole("button", { name: "Next" }));
        rerender(<Page tourSteps={steps()} onEnd={() => {}} />);
        act(() => screen.getByRole("button", { name: "Next" }).focus());
        rerender(<Page tourSteps={waitingSecond} onEnd={() => {}} />);
      }

      const next = screen.getByRole("button", { name: "Next" });
      expect(next).toBeDisabled();
      expect(popover()).toHaveAccessibleName("Example tour: Second step");
      expect(popover()).toHaveFocus();
    },
  );

  it("leaves the focus on the page after it moved there from Next", () => {
    blurButtonsWhenDisabled();
    const { rerender } = render(<Page tourSteps={steps()} onEnd={() => {}} />);
    act(() => screen.getByRole("button", { name: "Next" }).focus());
    const target = screen.getByRole("button", { name: /Target clicked/ });
    act(() => target.focus());

    rerender(<Page tourSteps={steps({ first: { ready: false } })} onEnd={() => {}} />);

    expect(target).toHaveFocus();
  });

  it("leaves the focus on the page when a step starts waiting", () => {
    const { rerender } = render(<Page tourSteps={steps()} onEnd={() => {}} />);
    const target = screen.getByRole("button", { name: /Target clicked/ });
    act(() => target.focus());

    rerender(<Page tourSteps={steps({ first: { ready: false } })} onEnd={() => {}} />);

    expect(target).toHaveFocus();
  });

  it("ends with Escape, and only once", () => {
    const onEnd = vi.fn();
    render(<Page tourSteps={steps()} onEnd={onEnd} />);

    fireEvent.keyDown(document, { key: "Escape" });
    fireEvent.keyDown(document, { key: "Escape" });

    expect(onEnd).toHaveBeenCalledExactlyOnceWith("dismissed");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("ignores an Escape another component already handled", () => {
    const onEnd = vi.fn();
    render(<Page tourSteps={steps()} onEnd={onEnd} />);

    const event = new KeyboardEvent("keydown", { key: "Escape", cancelable: true });
    event.preventDefault();
    document.dispatchEvent(event);

    expect(onEnd).not.toHaveBeenCalled();
    expect(popover()).toBeInTheDocument();
  });

  it.each(["dismissed", "unmounted"])("removes its listeners once %s", (how) => {
    const disconnect = vi.spyOn(MutationObserver.prototype, "disconnect");
    const removeWindow = vi.spyOn(window, "removeEventListener");
    const removeDocument = vi.spyOn(document, "removeEventListener");
    const { unmount } = render(<Page tourSteps={steps()} onEnd={() => {}} />);

    if (how === "dismissed") {
      fireEvent.click(screen.getByRole("button", { name: "Close tour" }));
    } else {
      unmount();
    }

    expect(disconnect).toHaveBeenCalled();
    const windowEvents = removeWindow.mock.calls.map(([type]) => type);
    expect(windowEvents).toEqual(expect.arrayContaining(["resize", "scroll"]));
    expect(removeDocument.mock.calls.map(([type]) => type)).toContain("keydown");
  });

  it("shows a tour-level status below the step's content and above its controls, on every step", async () => {
    render(
      <GuidedTour
        label="Example tour"
        steps={steps()}
        onEnd={() => {}}
        status={<p data-testid="tour-status">Live status</p>}
      />,
    );

    const status = within(popover()).getByTestId("tour-status");
    const content = within(popover()).getByText("First content");
    const next = within(popover()).getByRole("button", { name: "Next" });
    expect(content.compareDocumentPosition(status) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(status.compareDocumentPosition(next) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    await userEvent.click(next);
    expect(within(popover()).getByText("Second content")).toBeInTheDocument();
    expect(within(popover()).getByTestId("tour-status")).toHaveTextContent("Live status");
  });

  it("shows no status when the tour has none", () => {
    render(<GuidedTour label="Example tour" steps={steps()} onEnd={() => {}} />);

    expect(within(popover()).queryByTestId("tour-status")).not.toBeInTheDocument();
    expect(within(popover()).queryByRole("status")).not.toBeInTheDocument();
  });
});
