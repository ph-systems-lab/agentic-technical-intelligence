import { act, render } from "@testing-library/react";
import { useEffect } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useInvestigationEvents } from "../investigations/events";
import type { InvestigationStatus } from "../investigations/investigations";
import { FakeEventSource } from "../test/eventSource";
import { jsonResponse, mockApi } from "../test/session";
import { MAX_ATTEMPTS, RETRY_DELAY_MS } from "./requests";
import {
  MAX_INTERRUPTION_MS,
  PROBE_INTERVAL_MS,
  useSseReplay,
  type SseReplayProgress,
} from "./useSseReplay";

const ID = "33333333-3333-3333-3333-333333333333";
const EVENTS_URL = `/api/investigations/${ID}/events`;
const PROBE_URL = `/api/demo/sse-replay/${ID}`;
const RUNNING = { status: "running", updated_at: "2026-11-25T10:00:00Z" };

function evidence(id: string) {
  return {
    id,
    source: "mcp:get_customer",
    outcome: "observed",
    summary: `Evidence ${id}`,
    observed_at: null,
  };
}

interface Harness {
  progress: SseReplayProgress;
  finished: boolean;
  retry: () => void;
  evidence: string[];
}

const harness: { current: Harness | null } = { current: null };

function record(state: Harness) {
  harness.current = state;
}

function Demo(props: Parameters<typeof useSseReplay>[0] & { evidence: string[] }) {
  const { progress, finished, retry } = useSseReplay(props);
  useEffect(() => record({ progress, finished, retry, evidence: props.evidence }));
  return null;
}

/** The investigation page's stream, with the demonstration while `demo` is set. */
function Page({ status, demo }: { status: InvestigationStatus; demo: boolean }) {
  const { activity, interrupt, resume } = useInvestigationEvents(ID, {
    onEnd: () => {},
    onStopped: () => {},
  });
  return demo ? (
    <Demo
      investigationId={ID}
      status={status}
      activity={activity}
      interrupt={interrupt}
      resume={resume}
      evidence={activity.evidence.map((item) => item.id)}
    />
  ) : null;
}

function current(): Harness {
  if (!harness.current) {
    throw new Error("The demonstration is not rendered");
  }
  return harness.current;
}

/** Answers probes with `answers` in turn, repeating the last; returns the probed cursors. */
function answerProbes(...answers: (Response | (() => Response))[]) {
  const probed: string[] = [];
  mockApi(undefined, (url) => {
    if (!url.startsWith(`${PROBE_URL}?`)) {
      return jsonResponse({}, 404);
    }
    probed.push(new URL(url, "http://localhost").searchParams.get("after") ?? "");
    const answer = answers.length > 1 ? answers.shift()! : answers[0];
    return typeof answer === "function" ? answer() : answer.clone();
  });
  return probed;
}

function probe(evidenceAfter: number, status: InvestigationStatus = "running") {
  return jsonResponse({
    investigation_id: ID,
    investigation_status: status,
    evidence_after: evidenceAfter,
  });
}

/** Lets pending promises, such as a probe's response, settle. */
async function settle(ms = 0) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

function renderPage(status: InvestigationStatus = "running") {
  const view = render(<Page status={status} demo />);
  return {
    ...view,
    setDemo: (demo: boolean) => view.rerender(<Page status={status} demo={demo} />),
  };
}

/** Opens the first stream and delivers evidence `ids` and a running status. */
function startLive(ids: string[]) {
  const source = FakeEventSource.latest();
  act(() => {
    source.open();
    ids.forEach((id) => source.emit("evidence", evidence(id), id));
    source.emit("status", RUNNING);
  });
  return source;
}

/** Delivers the resumed stream's events: `replayed` evidence, its first status, then `live`. */
function replay(replayed: string[], live: string[] = []) {
  const resumed = FakeEventSource.latest();
  act(() => {
    resumed.open();
    replayed.forEach((id) => resumed.emit("evidence", evidence(id), id));
    resumed.emit("status", RUNNING);
    live.forEach((id) => resumed.emit("evidence", evidence(id), id));
  });
  return resumed;
}

beforeEach(() => {
  vi.useFakeTimers();
  harness.current = null;
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("useSseReplay", () => {
  it("waits for the live stream to receive evidence before interrupting it", async () => {
    const probed = answerProbes(probe(0));
    renderPage();
    expect(current().progress.stage).toBe("waiting");

    const source = startLive([]);
    await settle();
    expect(current().progress.stage).toBe("waiting");
    expect(probed).toEqual([]);

    act(() => source.emit("evidence", evidence("a"), "a"));
    await settle();

    expect(source.readyState).toBe(FakeEventSource.CLOSED);
    expect(current().progress).toMatchObject({
      stage: "interrupted",
      probe: { missed: 0, stale: false, resumedWithout: null },
    });
    expect(probed).toEqual(["a"]);
  });

  it("does not interrupt after only the customer verification is recorded", async () => {
    const probed = answerProbes(probe(0));
    renderPage();
    const source = FakeEventSource.latest();
    act(() => {
      source.open();
      source.emit(
        "evidence",
        { ...evidence("check"), source: "investigation", outcome: null },
        "check",
      );
    });
    await settle(PROBE_INTERVAL_MS);

    expect(current().progress.stage).toBe("waiting");
    expect(source.readyState).toBe(FakeEventSource.OPEN);
    expect(probed).toEqual([]);

    act(() => source.emit("evidence", evidence("a"), "a"));
    await settle();

    expect(source.readyState).toBe(FakeEventSource.CLOSED);
    expect(probed).toEqual(["a"]);
  });

  it("stays interrupted until evidence is missed, then verifies its replay", async () => {
    const probed = answerProbes(probe(0), probe(0), probe(2));
    renderPage();
    startLive(["a", "b"]);
    await settle();
    expect(FakeEventSource.instances).toHaveLength(1);

    await settle(PROBE_INTERVAL_MS);
    expect(current().progress.stage).toBe("interrupted");
    await settle(PROBE_INTERVAL_MS);

    expect(probed).toEqual(["b", "b", "b"]);
    expect(FakeEventSource.latest().url).toBe(`${EVENTS_URL}?last_event_id=b`);
    expect(current().progress).toMatchObject({ stage: "resuming", probe: { missed: 2 } });

    replay(["c", "d"], ["e"]);

    expect(current().progress).toMatchObject({
      stage: "verified",
      outcome: { kind: "recovered", evidenceIds: ["c", "d"] },
    });
    expect(current().evidence).toEqual(["a", "b", "c", "d", "e"]);
    // Polling stopped once the stream resumed.
    await settle(PROBE_INTERVAL_MS * 3);
    expect(probed).toHaveLength(3);
  });

  it("never reports a full replay as a replay of missed evidence", async () => {
    answerProbes(probe(1));
    renderPage();
    startLive(["a"]);
    await settle();

    replay(["a", "b"]);

    expect(current().progress).toMatchObject({
      stage: "verified",
      outcome: { kind: "not_cursor_replay" },
    });
    expect(current().evidence).toEqual(["a", "b"]);
  });

  it("reports a stream lost before its replay could be verified", async () => {
    answerProbes(probe(1));
    renderPage();
    startLive(["a"]);
    await settle();
    const resumed = FakeEventSource.latest();

    act(() => {
      resumed.open();
      resumed.emit("evidence", evidence("b"), "b");
      resumed.disconnect();
    });

    expect(current().progress).toMatchObject({
      stage: "verified",
      outcome: { kind: "stream_lost" },
    });
  });

  it("resumes without a replay when the investigation finishes with nothing missed", async () => {
    answerProbes(probe(0, "completed"));
    renderPage();
    startLive(["a"]);
    await settle();

    expect(FakeEventSource.latest().url).toBe(`${EVENTS_URL}?last_event_id=a`);
    replay([]);

    expect(current().progress).toMatchObject({
      stage: "verified",
      probe: { missed: 0, resumedWithout: "finished" },
      outcome: { kind: "nothing_missed" },
    });
  });

  it("resumes after the time limit when no evidence is stored", async () => {
    const probed = answerProbes(probe(0));
    renderPage();
    startLive(["a"]);
    await settle();

    await settle(MAX_INTERRUPTION_MS - PROBE_INTERVAL_MS);
    expect(current().progress.stage).toBe("interrupted");
    await settle(PROBE_INTERVAL_MS);

    expect(current().progress).toMatchObject({
      stage: "resuming",
      probe: { resumedWithout: "time_limit" },
    });
    const count = probed.length;
    await settle(PROBE_INTERVAL_MS * 3);
    expect(probed).toHaveLength(count);
  });

  it("marks the missed count stale while probes fail, then continues", async () => {
    answerProbes(jsonResponse({}, 503), probe(1));
    renderPage();
    startLive(["a"]);
    await settle();

    expect(current().progress).toMatchObject({
      stage: "interrupted",
      probe: { missed: null, stale: true },
    });
    await settle(RETRY_DELAY_MS);

    expect(current().progress.stage).toBe("resuming");
  });

  it.each([
    [404, "unavailable"],
    [422, "unavailable"],
    [503, "error"],
  ] as const)("resumes the stream when the probe fails with %s", async (status, reason) => {
    const probed = answerProbes(jsonResponse({ detail: "No." }, status));
    vi.spyOn(console, "error").mockImplementation(() => {});
    renderPage();
    startLive(["a"]);
    await settle(RETRY_DELAY_MS * MAX_ATTEMPTS);

    expect(current().progress).toEqual({ stage: "failed", reason });
    expect(FakeEventSource.latest().url).toBe(`${EVENTS_URL}?last_event_id=a`);
    expect(probed).toHaveLength(status === 503 ? MAX_ATTEMPTS : 1);
  });

  it("runs again from a failure while the restored stream is still connecting", async () => {
    answerProbes(jsonResponse({}, 503), jsonResponse({}, 503), jsonResponse({}, 503), probe(0));
    vi.spyOn(console, "error").mockImplementation(() => {});
    renderPage();
    startLive(["a"]);
    await settle(RETRY_DELAY_MS * MAX_ATTEMPTS);
    expect(current().progress).toEqual({ stage: "failed", reason: "error" });
    const restored = FakeEventSource.latest();
    expect(restored.readyState).toBe(FakeEventSource.CONNECTING);

    act(() => current().retry());
    await settle();
    expect(current().progress.stage).toBe("waiting");
    expect(FakeEventSource.instances).toHaveLength(2);

    // The next run interrupts the restored stream only once it is live.
    act(() => {
      restored.open();
      restored.emit("status", RUNNING);
    });
    await settle();
    expect(restored.readyState).toBe(FakeEventSource.CLOSED);
    expect(current().progress).toMatchObject({
      stage: "interrupted",
      resumption: { seq: 2, after: "a" },
    });
  });

  it("restores the stream and stops probing when the demonstration is dismissed", async () => {
    const probed = answerProbes(probe(0));
    const { setDemo } = renderPage();
    startLive(["a"]);
    await settle();
    expect(probed).toHaveLength(1);

    setDemo(false);
    await settle(PROBE_INTERVAL_MS * 5);

    expect(probed).toHaveLength(1);
    const resumed = FakeEventSource.latest();
    expect(FakeEventSource.instances).toHaveLength(2);
    expect(resumed.url).toBe(`${EVENTS_URL}?last_event_id=a`);
    // The restored stream follows the investigation as usual, from where it left off.
    act(() => {
      resumed.open();
      resumed.emit("evidence", evidence("b"), "b");
      resumed.emit("status", RUNNING);
    });
    expect(resumed.readyState).toBe(FakeEventSource.OPEN);
  });

  it("ignores a probe answered after the demonstration was dismissed", async () => {
    const answers: ((response: Response) => void)[] = [];
    mockApi(undefined, () => new Promise<Response>((resolve) => answers.push(resolve)));
    const { setDemo } = renderPage();
    const source = startLive(["a"]);
    await settle();
    setDemo(false);
    const restored = FakeEventSource.latest();
    act(() => {
      restored.open();
      restored.emit("status", RUNNING);
    });
    // Shown again before more evidence: the new interruption resumes after the same evidence.
    setDemo(true);
    await settle();
    expect(current().progress).toMatchObject({ stage: "interrupted", resumption: { seq: 2 } });
    expect(answers).toHaveLength(2);

    answers[0](probe(1));
    await settle();

    expect(source.readyState).toBe(FakeEventSource.CLOSED);
    expect(restored.readyState).toBe(FakeEventSource.CLOSED);
    expect(FakeEventSource.instances).toHaveLength(2);
    expect(current().progress.stage).toBe("interrupted");
  });

  it("runs again on retry without results of the earlier run", async () => {
    const probed = answerProbes(probe(1), probe(0), probe(1));
    renderPage();
    startLive(["a"]);
    await settle();
    replay(["b"]);
    expect(current().progress).toMatchObject({ outcome: { kind: "recovered" } });

    act(() => current().retry());
    await settle();

    expect(probed).toEqual(["a", "b"]);
    expect(current().progress).toMatchObject({
      stage: "interrupted",
      resumption: { seq: 2, after: "b" },
      probe: { missed: 0 },
    });
    await settle(PROBE_INTERVAL_MS);
    replay(["c"]);
    expect(current().progress).toMatchObject({
      outcome: { kind: "recovered", evidenceIds: ["c"] },
    });
  });

  it("reports a finished investigation, which a retry cannot run on", async () => {
    answerProbes(probe(0));
    renderPage("completed");
    startLive(["a"]);
    await settle();

    expect(current().progress).toEqual({ stage: "finished" });
    expect(current().finished).toBe(true);
    act(() => current().retry());
    expect(FakeEventSource.instances).toHaveLength(1);
  });
});
