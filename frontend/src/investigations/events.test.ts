import { act, renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { FakeEventSource } from "../test/eventSource";
import { useInvestigationEvents } from "./events";

const ID = "11111111-1111-1111-1111-111111111111";
const OTHER_ID = "22222222-2222-2222-2222-222222222222";
const URL = `/api/investigations/${ID}/events`;

function evidence(id: string) {
  return {
    id,
    source: "mcp:get_customer",
    outcome: "observed",
    summary: `Evidence ${id}`,
    observed_at: "2026-11-25T10:00:00Z",
  };
}

const RUNNING = { status: "running", updated_at: "2026-11-25T10:00:00Z" };
const COMPLETED = { status: "completed", updated_at: "2026-11-25T10:05:00Z" };

function renderEvents(id: string = ID) {
  const handlers = { onEnd: vi.fn(), onStopped: vi.fn() };
  const hook = renderHook(({ id }) => useInvestigationEvents(id, handlers), {
    initialProps: { id },
  });
  return { ...hook, handlers };
}

/** Opens the stream and delivers evidence `ids` and a running status, as the API does. */
function startLive(ids: string[]) {
  const source = FakeEventSource.latest();
  act(() => {
    source.open();
    ids.forEach((id) => source.emit("evidence", evidence(id), id));
    source.emit("status", RUNNING);
  });
  return source;
}

const evidenceIds = (result: { current: ReturnType<typeof useInvestigationEvents> }) =>
  result.current.activity.evidence.map((item) => item.id);

describe("useInvestigationEvents", () => {
  it("lets the browser reconnect a lost stream on its own, without opening another", () => {
    const { result } = renderEvents();
    const source = startLive(["a"]);

    act(() => source.disconnect());
    expect(result.current.activity.connection).toBe("reconnecting");
    act(() => {
      source.open();
      source.emit("evidence", evidence("b"), "b");
    });

    expect(FakeEventSource.instances).toHaveLength(1);
    expect(source.url).toBe(URL);
    expect(result.current.activity.connection).toBe("live");
    expect(evidenceIds(result)).toEqual(["a", "b"]);
    expect(result.current.activity.resumption).toBeNull();
  });

  it("interrupts only a live stream that has received evidence", () => {
    const { result } = renderEvents();
    act(() => result.current.interrupt());
    expect(result.current.activity.connection).toBe("connecting");

    const source = startLive([]);
    act(() => result.current.interrupt());

    expect(source.readyState).toBe(FakeEventSource.OPEN);
    expect(result.current.activity.connection).toBe("live");
    expect(result.current.activity.resumption).toBeNull();
  });

  it("closes the stream on interrupt and ignores the closed stream's callbacks", () => {
    const { result, handlers } = renderEvents();
    const source = startLive(["a", "b"]);

    act(() => result.current.interrupt());
    act(() => result.current.interrupt());
    // A callback of the closed stream arriving late changes nothing.
    act(() => source.onerror?.(new Event("error")));

    expect(source.readyState).toBe(FakeEventSource.CLOSED);
    expect(FakeEventSource.instances).toHaveLength(1);
    expect(result.current.activity.connection).toBe("interrupted");
    expect(result.current.activity.resumption).toEqual({
      seq: 1,
      received: ["a", "b"],
      after: "b",
      replayed: [],
      boundary: "interrupted",
    });
    expect(handlers.onStopped).not.toHaveBeenCalled();
  });

  it("resumes after the last evidence and separates the replay from later evidence", () => {
    const { result } = renderEvents();
    startLive(["a"]);
    act(() => result.current.interrupt());

    act(() => result.current.resume("a"));
    act(() => result.current.resume("a"));

    expect(FakeEventSource.instances).toHaveLength(2);
    const resumed = FakeEventSource.latest();
    expect(resumed.url).toBe(`${URL}?last_event_id=a`);
    expect(result.current.activity.connection).toBe("connecting");
    expect(result.current.activity.resumption?.boundary).toBe("pending");

    act(() => {
      resumed.open();
      resumed.emit("evidence", evidence("b"), "b");
      resumed.emit("evidence", evidence("c"), "c");
    });
    expect(result.current.activity.resumption?.replayed).toEqual(["b", "c"]);
    act(() => {
      resumed.emit("status", RUNNING);
      resumed.emit("evidence", evidence("d"), "d");
    });

    expect(result.current.activity.resumption).toMatchObject({
      replayed: ["b", "c"],
      boundary: "reached",
    });
    expect(evidenceIds(result)).toEqual(["a", "b", "c", "d"]);
    expect(result.current.activity.connection).toBe("live");
  });

  it("records evidence the resumed stream repeats, while showing it once", () => {
    const { result } = renderEvents();
    startLive(["a"]);
    act(() => result.current.interrupt());
    act(() => result.current.resume("a"));
    const resumed = FakeEventSource.latest();

    act(() => {
      resumed.open();
      resumed.emit("evidence", evidence("a"), "a");
      resumed.emit("evidence", evidence("b"), "b");
      resumed.emit("status", RUNNING);
    });

    expect(result.current.activity.resumption?.replayed).toEqual(["a", "b"]);
    expect(evidenceIds(result)).toEqual(["a", "b"]);
  });

  it("ignores a resume that does not match the interruption", () => {
    const { result } = renderEvents();
    startLive(["a", "b"]);

    act(() => result.current.resume("b"));
    expect(FakeEventSource.instances).toHaveLength(1);

    act(() => result.current.interrupt());
    act(() => result.current.resume("a"));

    expect(FakeEventSource.instances).toHaveLength(1);
    expect(result.current.activity.connection).toBe("interrupted");
  });

  it("marks the replay lost when the resumed stream fails before its first status", () => {
    const { result } = renderEvents();
    startLive(["a"]);
    act(() => result.current.interrupt());
    act(() => result.current.resume("a"));
    const resumed = FakeEventSource.latest();

    act(() => {
      resumed.open();
      resumed.emit("evidence", evidence("b"), "b");
      resumed.disconnect();
    });
    expect(result.current.activity.resumption?.boundary).toBe("lost");
    expect(result.current.activity.connection).toBe("reconnecting");

    // The browser then reconnects the resumed stream on its own, as for any stream.
    act(() => {
      resumed.open();
      resumed.emit("evidence", evidence("c"), "c");
      resumed.emit("status", RUNNING);
    });

    expect(FakeEventSource.instances).toHaveLength(2);
    expect(result.current.activity.resumption).toMatchObject({
      replayed: ["b"],
      boundary: "lost",
    });
    expect(evidenceIds(result)).toEqual(["a", "b", "c"]);
    expect(result.current.activity.connection).toBe("live");
  });

  it("keeps a verified replay when the resumed stream later reconnects or ends", () => {
    const { result, handlers } = renderEvents();
    startLive(["a"]);
    act(() => result.current.interrupt());
    act(() => result.current.resume("a"));
    const resumed = FakeEventSource.latest();
    act(() => {
      resumed.open();
      resumed.emit("evidence", evidence("b"), "b");
      resumed.emit("status", RUNNING);
      resumed.disconnect();
    });
    expect(result.current.activity.connection).toBe("reconnecting");

    act(() => {
      resumed.open();
      resumed.emit("status", COMPLETED);
      resumed.emit("end", COMPLETED);
    });

    expect(result.current.activity.resumption).toMatchObject({
      replayed: ["b"],
      boundary: "reached",
    });
    expect(result.current.activity.connection).toBe("ended");
    expect(handlers.onEnd).toHaveBeenCalledTimes(1);
  });

  it("treats the end of a resumed stream as its replay boundary", () => {
    const { result } = renderEvents();
    startLive(["a"]);
    act(() => result.current.interrupt());
    act(() => result.current.resume("a"));
    const resumed = FakeEventSource.latest();

    act(() => {
      resumed.open();
      resumed.emit("evidence", evidence("b"), "b");
      resumed.emit("end", COMPLETED);
    });

    expect(result.current.activity.resumption).toMatchObject({
      replayed: ["b"],
      boundary: "reached",
    });
  });

  it("reconnects a stopped resumed stream from the start, losing an unfinished replay", () => {
    const { result, handlers } = renderEvents();
    startLive(["a"]);
    act(() => result.current.interrupt());
    act(() => result.current.resume("a"));
    act(() => FakeEventSource.latest().fail());
    expect(handlers.onStopped).toHaveBeenCalledTimes(1);
    expect(result.current.activity.resumption?.boundary).toBe("lost");

    act(() => result.current.reconnect());

    expect(FakeEventSource.instances).toHaveLength(3);
    expect(FakeEventSource.latest().url).toBe(URL);
    expect(result.current.activity.connection).toBe("connecting");
    expect(result.current.activity.resumption?.boundary).toBe("lost");
  });

  it("follows another investigation from the start while one is interrupted", () => {
    const { result, rerender } = renderEvents();
    startLive(["a"]);
    act(() => result.current.interrupt());

    rerender({ id: OTHER_ID });

    expect(FakeEventSource.latest().url).toBe(`/api/investigations/${OTHER_ID}/events`);
    expect(result.current.activity.connection).toBe("connecting");
    expect(result.current.activity.resumption).toBeNull();
  });

  it("numbers each interruption", () => {
    const { result } = renderEvents();
    startLive(["a"]);
    act(() => result.current.interrupt());
    act(() => result.current.resume("a"));
    const resumed = FakeEventSource.latest();
    act(() => {
      resumed.open();
      resumed.emit("evidence", evidence("b"), "b");
      resumed.emit("status", RUNNING);
    });

    act(() => result.current.interrupt());

    expect(result.current.activity.resumption).toEqual({
      seq: 2,
      received: ["a", "b"],
      after: "b",
      replayed: [],
      boundary: "interrupted",
    });
  });
});

function workflowEvent(id: string, kind: string) {
  return { id, kind, created_at: "2026-11-25T10:01:00Z" };
}

const workflowKinds = (result: { current: ReturnType<typeof useInvestigationEvents> }) =>
  result.current.activity.workflowEvents.map((item) => item.kind);

describe("workflow activity", () => {
  it("is added as it arrives on a live stream", () => {
    const { result } = renderEvents();
    const source = startLive(["a"]);

    act(() => source.emit("activity", workflowEvent("p", "diagnosis_started")));
    expect(workflowKinds(result)).toEqual(["diagnosis_started"]);
    act(() => source.emit("activity", workflowEvent("r", "review_started")));

    expect(workflowKinds(result)).toEqual(["diagnosis_started", "review_started"]);
  });

  it("is added once when a reconnecting stream replays it", () => {
    const { result } = renderEvents();
    const source = startLive(["a"]);
    act(() => source.emit("activity", workflowEvent("p", "diagnosis_started")));

    act(() => source.disconnect());
    act(() => {
      source.open();
      // The browser resumes evidence after "a"; activity is replayed in full.
      source.emit("activity", workflowEvent("p", "diagnosis_started"));
      source.emit("activity", workflowEvent("r", "review_started"));
      source.emit("status", RUNNING);
    });

    expect(workflowKinds(result)).toEqual(["diagnosis_started", "review_started"]);
    expect(evidenceIds(result)).toEqual(["a"]);
  });

  it("is added once when a new stream replays it after reconnecting", () => {
    const { result } = renderEvents();
    const first = startLive(["a"]);
    act(() => {
      first.emit("activity", workflowEvent("p", "diagnosis_started"));
      first.fail();
    });
    expect(result.current.activity.connection).toBe("stopped");

    act(() => result.current.reconnect());
    const second = startLive(["a"]);
    act(() => second.emit("activity", workflowEvent("p", "diagnosis_started")));

    expect(second).not.toBe(first);
    expect(workflowKinds(result)).toEqual(["diagnosis_started"]);
  });

  it("never moves the evidence cursor a resumed stream starts from", () => {
    const { result } = renderEvents();
    const source = startLive(["a"]);
    act(() => source.emit("activity", workflowEvent("p", "diagnosis_started")));

    act(() => result.current.interrupt());
    act(() => result.current.resume("a"));

    expect(FakeEventSource.latest().url).toBe(`${URL}?last_event_id=a`);
  });

  it("ignores malformed activity", () => {
    const { result } = renderEvents();
    const source = startLive([]);
    const error = vi.spyOn(console, "error").mockImplementation(() => {});

    act(() => {
      source.emit("activity", {
        id: "",
        kind: "review_started",
        created_at: "2026-11-25T10:00:00Z",
      });
      source.emit("activity", { id: "x", kind: 1, created_at: "2026-11-25T10:00:00Z" });
      source.emit("activity", { id: "y", kind: "review_started", created_at: "not a time" });
      source.emit("activity", "not json");
    });

    expect(workflowKinds(result)).toEqual([]);
    expect(error).toHaveBeenCalledTimes(4);
    error.mockRestore();
  });
});
