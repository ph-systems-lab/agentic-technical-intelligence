import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";
import {
  INITIAL_ACTIVITY,
  type StreamConnection,
  type WorkflowEvent,
} from "../investigations/events";
import { FindingsEvidence } from "../investigations/FindingsEvidence";
import type {
  Diagnosis,
  EvidenceReference,
  InvestigationStatus,
  ValidationOutcome,
} from "../investigations/investigations";
import { ActivityAnnouncer, ActivityPanelContent } from "./ActivityPanel";

const INVESTIGATION = {
  status: "running" as const,
  customer_access_verified_at: null,
  created_at: "2026-11-25T10:00:00Z",
  updated_at: "2026-11-25T10:00:00Z",
  validation_outcome: null,
};

const VERIFIED_AT = "2026-11-25T10:00:00.500Z";

/** The workflow's own record that it verified the customer; not a diagnostic tool's evidence. */
const CONTEXT_VERIFIED: EvidenceReference = {
  id: "e0000000-0000-0000-0000-000000000000",
  source: "investigation",
  outcome: null,
  summary: "Investigation context verified against the assigned customer.",
  observed_at: "2026-11-25T10:00:01Z",
};

const INCIDENTS: EvidenceReference = {
  id: "e0000000-0000-0000-0000-000000000001",
  source: "mcp:get_service_incidents",
  outcome: "observed",
  summary: "No service incidents matched.",
  observed_at: "2026-11-25T10:00:30Z",
};

function renderFindingsEvidence(
  streamedEvidence: EvidenceReference[],
  diagnosis: Diagnosis | null,
) {
  render(
    <MemoryRouter>
      <FindingsEvidence
        diagnosis={diagnosis}
        validationOutcome={null}
        findingsMessage="Findings appear once the investigation completes."
        streamedEvidence={streamedEvidence}
        connection="ended"
        finished
        onReconnect={() => {}}
        focusRequest={null}
      />
    </MemoryRouter>,
  );
}

describe("the customer verification", () => {
  // Older investigations recorded the verification only as evidence; some have both records.
  it.each([
    { recorded: "only as evidence", verifiedAt: null, evidence: [CONTEXT_VERIFIED, INCIDENTS] },
    { recorded: "only as a time", verifiedAt: VERIFIED_AT, evidence: [INCIDENTS] },
    { recorded: "as both", verifiedAt: VERIFIED_AT, evidence: [CONTEXT_VERIFIED, INCIDENTS] },
  ])("is shown once in Activity as a security check, recorded $recorded", (recordedAs) => {
    render(
      <ActivityPanelContent
        investigation={{ ...INVESTIGATION, customer_access_verified_at: recordedAs.verifiedAt }}
        activity={{
          ...INITIAL_ACTIVITY,
          connection: "live",
          startedAt: "2026-11-25T10:00:00Z",
          evidence: recordedAs.evidence,
        }}
        onReconnect={() => {}}
      />,
    );

    const entries = within(screen.getByRole("list", { name: "Activity timeline" })).getAllByRole(
      "listitem",
    );
    const titles = entries.map((entry) => entry.querySelector("p")?.textContent);
    expect(titles).toEqual([
      "Queued",
      "Started",
      "Customer access verified",
      "Evidence collected: Service incidents",
      "Investigating…",
    ]);
    const verification = entries[2];
    expect(verification.querySelector("time")).toHaveAttribute(
      "datetime",
      recordedAs.verifiedAt ?? CONTEXT_VERIFIED.observed_at,
    );
    expect(verification).toHaveTextContent("The engineer's access to this customer was confirmed.");
    expect(verification).not.toHaveTextContent("Evidence collected");
    // Evidence tour steps highlight diagnostic evidence only.
    expect(verification).not.toHaveAttribute("data-tour");
    expect(entries[3]).toHaveAttribute("data-tour", "activity-evidence");
  });

  it("is not shown, nor is a start, for an investigation denied before it started", () => {
    render(
      <ActivityPanelContent
        investigation={{ ...INVESTIGATION, status: "failed" }}
        activity={{ ...INITIAL_ACTIVITY, connection: "ended" }}
        onReconnect={() => {}}
      />,
    );

    expect(screen.queryByText("Customer access verified")).not.toBeInTheDocument();
    expect(screen.queryByText("Started")).not.toBeInTheDocument();
  });

  it("is not listed or counted as collected evidence", () => {
    renderFindingsEvidence([CONTEXT_VERIFIED, INCIDENTS], null);

    const group = screen.getByRole("region", { name: "All collected evidence" });
    expect(within(group).getByRole("heading")).toHaveTextContent("All collected evidence (1)");
    expect(within(group).getAllByRole("listitem")).toHaveLength(1);
    expect(group).toHaveTextContent(INCIDENTS.summary);
    expect(group).not.toHaveTextContent(CONTEXT_VERIFIED.summary);
  });

  it("is still listed when the diagnosis cites it, so links to it resolve", () => {
    renderFindingsEvidence([CONTEXT_VERIFIED, INCIDENTS], {
      confidence: "low",
      confidence_label: "Low",
      root_cause: {
        statement: "The customer context is valid.",
        evidence_ids: [CONTEXT_VERIFIED.id],
      },
      verified_facts: [],
      hypotheses: [],
      limitations: [],
      next_steps: [],
      escalation: { recommended: false, reason: null },
      supporting_evidence: [CONTEXT_VERIFIED],
      created_at: "2026-11-25T10:01:00Z",
    });

    const group = screen.getByRole("region", { name: "All collected evidence" });
    expect(within(group).getByRole("heading")).toHaveTextContent("All collected evidence (2)");
  });
});

describe("an interrupted event stream", () => {
  it("is explained in the activity timeline without offering to reconnect", () => {
    render(
      <ActivityPanelContent
        investigation={INVESTIGATION}
        activity={{ ...INITIAL_ACTIVITY, connection: "interrupted" }}
        onReconnect={() => {}}
      />,
    );

    expect(screen.getByText("Live connection interrupted")).toBeInTheDocument();
    expect(screen.getByText(/The investigation keeps running on the server/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Reconnect" })).not.toBeInTheDocument();
  });

  it("marks the evidence list as possibly incomplete", () => {
    render(
      <MemoryRouter>
        <FindingsEvidence
          diagnosis={null}
          validationOutcome={null}
          findingsMessage="Findings appear once the investigation completes."
          streamedEvidence={[]}
          connection="interrupted"
          finished={false}
          onReconnect={() => {}}
          focusRequest={null}
        />
      </MemoryRouter>,
    );

    expect(
      screen.getByText("Connection interrupted. This list may be incomplete until it reconnects."),
    ).toBeInTheDocument();
  });

  it("is announced, and so is its recovery", () => {
    const announce = (connection: StreamConnection) => (
      <ActivityAnnouncer status="running" connection={connection} />
    );
    const { rerender } = render(announce("live"));

    rerender(announce("interrupted"));
    expect(screen.getByRole("status")).toHaveTextContent(/^Connection interrupted\.$/);
    rerender(announce("connecting"));
    rerender(announce("live"));

    expect(screen.getByRole("status")).toHaveTextContent(/^Live updates reconnected\.$/);
  });
});

function workflowEvent(kind: string, second: number): WorkflowEvent {
  return {
    id: `a0000000-0000-0000-0000-00000000000${second}`,
    kind,
    created_at: `2026-11-25T10:01:0${second}Z`,
  };
}

const PREPARING = workflowEvent("diagnosis_started", 1);
const REVIEWING = workflowEvent("review_started", 2);
const REVISING = workflowEvent("revision_started", 3);
const REREVIEWING = workflowEvent("revision_review_started", 4);

function renderTimeline({
  status = "running",
  validationOutcome = null,
  evidence = [INCIDENTS],
  workflowEvents = [],
}: {
  status?: InvestigationStatus;
  validationOutcome?: ValidationOutcome | null;
  evidence?: EvidenceReference[];
  workflowEvents?: WorkflowEvent[];
}) {
  render(
    <ActivityPanelContent
      investigation={{ ...INVESTIGATION, status, validation_outcome: validationOutcome }}
      activity={{
        ...INITIAL_ACTIVITY,
        connection: isFinished(status) ? "ended" : "live",
        startedAt: "2026-11-25T10:00:00Z",
        evidence,
        workflowEvents,
      }}
      onReconnect={() => {}}
    />,
  );
  return within(screen.getByRole("list", { name: "Activity timeline" }))
    .getAllByRole("listitem")
    .map((entry) => entry.querySelector("p")?.textContent);
}

function isFinished(status: InvestigationStatus) {
  return status === "completed" || status === "failed";
}

const COLLECTED = ["Queued", "Started", "Evidence collected: Service incidents"];

describe("diagnosis activity", () => {
  it("shows each phase after evidence collection, in workflow order, while running", () => {
    // Received out of order, as a reconnecting stream may replay them.
    const titles = renderTimeline({ workflowEvents: [REVIEWING, REVISING, PREPARING] });

    expect(titles).toEqual([
      ...COLLECTED,
      "Preparing diagnosis",
      "Reviewing diagnosis",
      "Revising diagnosis",
      "Investigating…",
    ]);
  });

  it("keeps evidence stored after a phase before the phases", () => {
    // Activity is best-effort: the last evidence may arrive just after the diagnosis started.
    const late: EvidenceReference = { ...INCIDENTS, id: "late", source: "mcp:get_customer" };

    const titles = renderTimeline({ evidence: [INCIDENTS, late], workflowEvents: [PREPARING] });

    expect(titles).toEqual([
      ...COLLECTED,
      "Evidence collected: Customer account",
      "Preparing diagnosis",
      "Investigating…",
    ]);
  });

  it.each([
    {
      outcome: "accepted" as const,
      status: "completed" as const,
      events: [PREPARING, REVIEWING],
      expected: ["Preparing diagnosis", "Reviewing diagnosis", "Diagnosis passed review"],
      end: "Completed",
    },
    {
      outcome: "accepted" as const,
      status: "completed" as const,
      events: [PREPARING, REVIEWING, REVISING, REREVIEWING],
      expected: [
        "Preparing diagnosis",
        "Reviewing diagnosis",
        "Revising diagnosis",
        "Reviewing revised diagnosis",
        "Diagnosis passed review",
      ],
      end: "Completed",
    },
    {
      outcome: "unavailable" as const,
      status: "completed" as const,
      events: [PREPARING, REVIEWING],
      expected: ["Preparing diagnosis", "Reviewing diagnosis", "Review unavailable"],
      end: "Completed",
    },
    {
      outcome: "unsuccessful" as const,
      status: "failed" as const,
      events: [PREPARING, REVIEWING],
      expected: ["Preparing diagnosis", "Reviewing diagnosis", "Review unsuccessful"],
      end: "Failed",
    },
  ])(
    "shows the review outcome $outcome before the final status",
    ({ outcome, status, events, expected, end }) => {
      const titles = renderTimeline({ status, validationOutcome: outcome, workflowEvents: events });

      expect(titles).toEqual([...COLLECTED, ...expected, end]);
    },
  );

  it("explains an unavailable review in plain language, without validator details", () => {
    renderTimeline({
      status: "completed",
      validationOutcome: "unavailable",
      workflowEvents: [PREPARING, REVIEWING],
    });

    expect(screen.getByText("The diagnosis could not be independently reviewed.")).toBeVisible();
    expect(screen.queryByText(/validat/i)).toBeNull();
  });

  it("shows the review outcome even when phase markers are missing", () => {
    // A worker that exited abruptly may leave a phase unrecorded; nothing is inferred in its place.
    const titles = renderTimeline({
      status: "completed",
      validationOutcome: "accepted",
      workflowEvents: [PREPARING],
    });

    expect(titles).toEqual([
      ...COLLECTED,
      "Preparing diagnosis",
      "Diagnosis passed review",
      "Completed",
    ]);
  });

  it("does not imply a review when none was required", () => {
    const titles = renderTimeline({
      status: "completed",
      validationOutcome: "not_required",
      workflowEvents: [PREPARING],
    });

    expect(titles).toEqual([...COLLECTED, "Preparing diagnosis", "Completed"]);
  });

  it("shows no diagnosis activity or review for historical investigations", () => {
    const titles = renderTimeline({ status: "completed", validationOutcome: null });

    expect(titles).toEqual([...COLLECTED, "Completed"]);
  });

  it("shows no review outcome until the investigation has finished", () => {
    // The persisted outcome is loaded again when the stream ends; a stale one is never shown early.
    const titles = renderTimeline({ validationOutcome: "accepted", workflowEvents: [PREPARING] });

    expect(titles).toEqual([...COLLECTED, "Preparing diagnosis", "Investigating…"]);
  });

  it("ignores activity kinds it does not know", () => {
    const titles = renderTimeline({
      workflowEvents: [workflowEvent("hypothesis_started", 5), PREPARING],
    });

    expect(titles).toEqual([...COLLECTED, "Preparing diagnosis", "Investigating…"]);
  });
});
