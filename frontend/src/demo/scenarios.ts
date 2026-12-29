/**
 * A prepared customer problem that a demonstration starts a real investigation for.
 *
 * It holds only what an engineer would know before investigating: the customer and the reported
 * problem. Expected diagnoses, confidence, and other evaluation answers stay in the synthetic
 * dataset's ground truth and must never be added here, so the demonstration cannot show or hint
 * at a prepared result.
 */
export interface DemoScenario {
  customerReference: string;
  customerName: string;
  /** Sent unchanged as the investigation's problem description. */
  problemDescription: string;
}

/**
 * The AI investigation demonstration's problem: the engineer prompt of synthetic scenario
 * `SYN-IMPORT-003`. It asks about both import failures and a suspected platform outage, which
 * encourages the agent to consult more than one diagnostic source; the outcome, including an
 * inconclusive one, is never prepared. Demo operators are assigned its customer by the local
 * synthetic data seeder.
 */
export const AI_INVESTIGATION_SCENARIO: DemoScenario = {
  customerReference: "CUST-2010",
  customerName: "Bluehaven Manufacturing",
  problemDescription:
    "Bluehaven Manufacturing has repeated nightly inventory import failures. The customer thinks " +
    "the platform had an outage. Can we confirm a single root cause?",
};

export const AI_INVESTIGATION_DEMO_PATH = "/demo/ai-investigation";

/** Value of the `tour` query parameter that marks an investigation opened from this demo. */
export const AI_INVESTIGATION_TOUR = "ai-investigation";

/**
 * Query parameter asking a page to show a Demo Mode tour. It is only a UI instruction: a tour is
 * shown only after a fresh Demo Mode access check succeeds.
 */
export const TOUR_SEARCH_PARAM = "tour";

/**
 * The Worker Recovery demonstration's problem. It reuses the AI investigation's problem, whose
 * investigation usually calls several diagnostic tools, so evidence is stored well before it
 * completes and the worker can be interrupted at the verified processing point the API requires.
 */
export const WORKER_RECOVERY_SCENARIO: DemoScenario = AI_INVESTIGATION_SCENARIO;

/** Value of the `tour` query parameter that marks an investigation opened from this demo. */
export const WORKER_RECOVERY_TOUR = "worker-recovery";

/**
 * The SSE Reconnection demonstration's problem. It reuses the AI investigation's problem, which
 * leads the agent to more than one diagnostic tool, so evidence is likely to be stored while the
 * stream is interrupted after the first.
 */
export const SSE_REPLAY_SCENARIO: DemoScenario = AI_INVESTIGATION_SCENARIO;

/** Value of the `tour` query parameter that marks an investigation opened from this demo. */
export const SSE_REPLAY_TOUR = "sse-replay";

export const CUSTOMER_ISOLATION_DEMO_PATH = "/demo/customer-isolation";

/**
 * The prepared investigations the Customer Isolation demonstration requests, both as the demo
 * operator: one of a customer assigned to them, one of a customer that is not. The local demo
 * seeder (`scripts/seed_demo_engineers.py`) stores them with these IDs; a test keeps both in sync.
 * They are fixed, so the demonstration can never be used to probe arbitrary investigations.
 */
export const CUSTOMER_ISOLATION_INVESTIGATIONS = {
  authorized: {
    id: "28c82a97-fd13-4c2a-ac0e-288649c492ab",
    customerReference: "CUST-1001",
    customerName: "Example Analytics Ltd",
  },
  restricted: {
    id: "b1f08512-636b-4b59-88f1-cbc70e702dd6",
    customerReference: "CUST-1003",
    customerName: "Harbor Logistics Inc.",
  },
} as const;
