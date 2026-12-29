import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { GuidedTour } from "../components/GuidedTour";
import type { WorkerRecoveryProgress } from "./useWorkerRecovery";
import type { RecoveryPhase, WorkerRecovery } from "./workerRecovery";
import { workerRecoveryTourSteps, type WorkerRecoveryTourState } from "./workerRecoveryTourSteps";

function recovery(phase: RecoveryPhase): WorkerRecovery {
  const interrupted = phase !== "requested" && phase !== "not_interrupted";
  return {
    investigation_id: "99999999-9999-9999-9999-999999999999",
    investigation_status: "running",
    phase,
    requested_at: "2026-11-25T10:01:05Z",
    requested_attempt: 1,
    interrupted_at: interrupted ? "2026-11-25T10:01:06Z" : null,
    interrupted_attempt: interrupted ? 1 : null,
    current_attempt: phase === "requested" || phase === "interrupted" ? 1 : 2,
    lease_expires_at: "2026-11-25T10:01:35Z",
  };
}

function tracking(phase: RecoveryPhase, timedOut = false): WorkerRecoveryProgress {
  return { stage: "tracking", recovery: recovery(phase), timedOut };
}

/** Shows the tour at the step titled `title` for `progress`; `retry` is a spy. */
async function showStep(progress: WorkerRecoveryProgress, title: string) {
  const retry = vi.fn();
  const state: WorkerRecoveryTourState = {
    status: "running",
    observedToolResult: true,
    progress,
    recovery: progress.stage === "tracking" ? progress.recovery : null,
    retry,
  };
  const steps = workerRecoveryTourSteps(state);
  const router = createMemoryRouter([
    {
      path: "/",
      element: <GuidedTour label="Worker recovery tour" steps={steps} onEnd={() => {}} />,
    },
  ]);
  render(<RouterProvider router={router} />);
  const index = steps.findIndex((step) => step.title === title);
  for (let step = 0; step < index; step += 1) {
    await userEvent.click(screen.getByRole("button", { name: "Next" }));
  }
  return { retry, dialog: screen.getByRole("dialog", { name: `Worker recovery tour: ${title}` }) };
}

describe("worker recovery tour steps", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("explains a requested-phase timeout and points at the worker's Demo Mode setting", async () => {
    const { dialog, retry } = await showStep(
      tracking("requested", true),
      "Interrupting the worker",
    );

    expect(dialog).toHaveTextContent("The worker has not acknowledged the interruption.");
    expect(dialog).toHaveTextContent("only when they run with Demo Mode enabled");
    await userEvent.click(within(dialog).getByRole("button", { name: "Check again" }));
    expect(retry).toHaveBeenCalledOnce();
  });

  it("explains an interrupted-phase timeout at the reclaim step", async () => {
    const { dialog, retry } = await showStep(tracking("interrupted", true), "Reclaiming the job");

    expect(dialog).toHaveTextContent("No worker has reclaimed the job yet.");
    await userEvent.click(within(dialog).getByRole("button", { name: "Check again" }));
    expect(retry).toHaveBeenCalledOnce();
  });

  it("shows the API's reason when it refused the interruption, and offers to try again", async () => {
    const { dialog, retry } = await showStep(
      { stage: "rejected", reason: "No worker is executing the investigation." },
      "Interrupting the worker",
    );

    expect(dialog).toHaveTextContent(
      "The API refused to interrupt the worker: No worker is executing the investigation.",
    );
    await userEvent.click(within(dialog).getByRole("button", { name: "Try again" }));
    expect(retry).toHaveBeenCalledOnce();
  });

  it("offers to check again after the status could not be read", async () => {
    const { dialog } = await showStep(
      { stage: "failed", reason: "error" },
      "Interrupting the worker",
    );

    expect(dialog).toHaveTextContent("The recovery status could not be read.");
    expect(within(dialog).getByRole("button", { name: "Check again" })).toBeInTheDocument();
  });

  it("waits, without claiming progress, while the interruption is being requested", async () => {
    const { dialog } = await showStep({ stage: "requesting" }, "Interrupting the worker");

    expect(dialog).toHaveTextContent("Asking the worker to stop…");
    expect(within(dialog).getByRole("button", { name: "Next" })).toBeDisabled();
  });
});
