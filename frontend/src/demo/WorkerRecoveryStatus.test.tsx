import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { WorkerRecoveryProgress } from "./useWorkerRecovery";
import type { RecoveryPhase, WorkerRecovery } from "./workerRecovery";
import { WorkerRecoveryStatus } from "./WorkerRecoveryStatus";

/** The server's time, from the response's `Date` header. */
const SERVER_NOW = Date.parse("2026-11-25T10:01:10Z");

/** A recovery state received now, with the server's clock at `SERVER_NOW` (or none). */
function recovery(
  phase: RecoveryPhase,
  leaseInSeconds: number | null,
  serverTime: number | null = SERVER_NOW,
): WorkerRecovery {
  return {
    investigation_id: "99999999-9999-9999-9999-999999999999",
    investigation_status: "running",
    phase,
    requested_at: "2026-11-25T10:01:05Z",
    requested_attempt: 1,
    interrupted_at: "2026-11-25T10:01:06Z",
    interrupted_attempt: 1,
    current_attempt: phase === "reclaimed" ? 2 : 1,
    lease_expires_at:
      leaseInSeconds === null ? null : new Date(SERVER_NOW + leaseInSeconds * 1000).toISOString(),
    received: { serverTime, monotonic: performance.now() },
  };
}

function tracking(state: WorkerRecovery, extra: { stale?: boolean; timedOut?: boolean } = {}) {
  return { stage: "tracking", recovery: state, timedOut: false, ...extra } as const;
}

function show(progress: WorkerRecoveryProgress, last: WorkerRecovery | null = null) {
  return render(<WorkerRecoveryStatus progress={progress} recovery={last} />);
}

function indicator() {
  return screen.getByRole("status", { name: "Recovery status" });
}

describe("recovery status indicator", () => {
  beforeEach(() => {
    vi.useFakeTimers({
      toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval", "Date", "performance"],
    });
    vi.setSystemTime(SERVER_NOW);
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("presents the acknowledgment as the confirmed fact, not an ongoing stop", () => {
    show(tracking(recovery("interrupted", 25)));

    expect(indicator()).toHaveTextContent(/^Interruption acknowledged Attempt 1 at /);
    expect(indicator()).not.toHaveTextContent(/stopping|stopped/);
  });

  it("counts down to the lease expiry, measured against the server's clock", () => {
    show(tracking(recovery("interrupted", 25)));

    expect(indicator()).toHaveTextContent("Lease expires in 25s");
    act(() => vi.advanceTimersByTime(1000));
    expect(indicator()).toHaveTextContent("Lease expires in 24s");
  });

  it.each([
    ["fast", 5 * 60_000],
    ["slow", -5 * 60_000],
  ])("is not affected by a %s browser clock", (_case, skew) => {
    vi.setSystemTime(SERVER_NOW + skew);

    show(tracking(recovery("interrupted", 25)));
    act(() => vi.advanceTimersByTime(5000));

    expect(indicator()).toHaveTextContent("Lease expires in 20s");
  });

  it("waits for a worker straight away when the lease has already expired", () => {
    show(tracking(recovery("interrupted", -3)));

    expect(indicator()).toHaveTextContent("Waiting for a worker to claim the job");
    expect(vi.getTimerCount()).toBe(0);
  });

  it("stops ticking at expiry, and never reports a reclaim the API has not", () => {
    show(tracking(recovery("interrupted", 2)));

    act(() => vi.advanceTimersByTime(3000));

    expect(indicator()).toHaveTextContent("Waiting for a worker to claim the job");
    expect(indicator()).not.toHaveTextContent(/Recovery in progress|Attempt 2/);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("does not count down without the server's time", () => {
    show(tracking(recovery("interrupted", 25, null)));

    expect(indicator()).toHaveTextContent("Waiting for the lease to expire");
    expect(indicator()).not.toHaveTextContent("Lease expires in");
    expect(vi.getTimerCount()).toBe(0);
  });

  it("adopts the first valid server time for the lease, then keeps that deadline", () => {
    const { rerender } = show(tracking(recovery("interrupted", 25, null)));
    expect(indicator()).toHaveTextContent("Waiting for the lease to expire");

    // The next poll carries a valid Date header: 23 s are left by the server's clock.
    act(() => vi.advanceTimersByTime(2000));
    rerender(
      <WorkerRecoveryStatus
        progress={tracking(recovery("interrupted", 25, SERVER_NOW + 2000))}
        recovery={null}
      />,
    );
    expect(indicator()).toHaveTextContent("Lease expires in 23s");

    // A later header that rounds differently would give 24 s; the adopted deadline stays.
    act(() => vi.advanceTimersByTime(1000));
    rerender(
      <WorkerRecoveryStatus
        progress={tracking(recovery("interrupted", 25, SERVER_NOW + 1000))}
        recovery={null}
      />,
    );
    expect(indicator()).toHaveTextContent("Lease expires in 22s");
  });

  it("is hidden from screen readers, so the status is not announced every second", () => {
    show(tracking(recovery("interrupted", 25)));

    expect(screen.getByText("Lease expires in 25s")).toHaveAttribute("aria-hidden", "true");
  });

  it("stops, leaving no timer behind, once the API reports a reclaim", () => {
    const { rerender } = show(tracking(recovery("interrupted", 25)));
    expect(vi.getTimerCount()).toBe(1);

    rerender(
      <WorkerRecoveryStatus progress={tracking(recovery("reclaimed", 30))} recovery={null} />,
    );

    expect(indicator()).toHaveTextContent("Recovery in progress Attempt 2 is running");
    expect(indicator()).not.toHaveTextContent("Lease expires");
    expect(vi.getTimerCount()).toBe(0);
  });

  it.each(["requested", "reclaimed", "recovered"] as const)(
    "shows no countdown while %s",
    (phase) => {
      show(tracking(recovery(phase, 25)));

      expect(indicator()).not.toHaveTextContent(/Lease expires|claim the job|lease to expire/);
      expect(vi.getTimerCount()).toBe(0);
    },
  );

  it.each([
    ["while reads keep failing", { stale: true }, "Last known · checking again…"],
    ["once polling has timed out", { timedOut: true }, "Last known · no longer updating"],
  ])("marks the phase as last known %s, without a countdown", (_case, extra, note) => {
    show(tracking(recovery("interrupted", 25), extra));

    expect(indicator()).toHaveTextContent(`Interruption acknowledged ${note}`);
    expect(indicator()).toHaveClass("text-muted");
    expect(indicator()).not.toHaveTextContent(/Lease expires|claim the job/);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("shows the last phase read when the status can no longer be read", () => {
    show({ stage: "failed", reason: "error" }, recovery("reclaimed", 30));

    expect(indicator()).toHaveTextContent("Recovery in progress Last known · could not be read");
    expect(indicator()).toHaveClass("text-muted");
  });

  it("shows nothing when the demonstration is unavailable", () => {
    show({ stage: "failed", reason: "unavailable" }, recovery("reclaimed", 30));

    expect(screen.queryByRole("status", { name: "Recovery status" })).not.toBeInTheDocument();
  });
});
