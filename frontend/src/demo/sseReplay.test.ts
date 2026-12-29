import { describe, expect, it } from "vitest";
import type { StreamResumption } from "../investigations/events";
import type { EvidenceReference } from "../investigations/investigations";
import { connectionDetail, replayOutcome } from "./sseReplay";

function shown(...ids: string[]): EvidenceReference[] {
  return ids.map((id) => ({
    id,
    source: "mcp:get_customer",
    outcome: "observed",
    summary: id,
    observed_at: null,
  }));
}

function resumption(
  replayed: string[],
  boundary: StreamResumption["boundary"] = "reached",
): StreamResumption {
  return { seq: 1, received: ["a", "b"], after: "b", replayed, boundary };
}

describe("replayOutcome", () => {
  it("waits while the stream is interrupted or replaying", () => {
    expect(replayOutcome(resumption([], "interrupted"), shown("a", "b"), null)).toBeNull();
    expect(replayOutcome(resumption(["c"], "pending"), shown("a", "b", "c"), 1)).toBeNull();
  });

  it("reports confirmed missed evidence recovered once, in order, after the evidence before", () => {
    expect(replayOutcome(resumption(["c", "d"]), shown("a", "b", "c", "d", "e"), 2)).toEqual({
      kind: "recovered",
      evidenceIds: ["c", "d"],
    });
  });

  it("counts evidence stored between the last answer and the resume as recovered", () => {
    expect(replayOutcome(resumption(["c", "d"]), shown("a", "b", "c", "d"), 1)).toEqual({
      kind: "recovered",
      evidenceIds: ["c", "d"],
    });
  });

  it("reports a reconnection without missed evidence", () => {
    expect(replayOutcome(resumption([]), shown("a", "b", "e"), 0)).toEqual({
      kind: "nothing_missed",
    });
    expect(replayOutcome(resumption([]), shown("a", "b"), null)).toEqual({
      kind: "nothing_missed",
    });
  });

  it("never reports recovery with less evidence than the server confirmed", () => {
    // For example when an evidence event had invalid data and was ignored.
    expect(replayOutcome(resumption(["c"]), shown("a", "b", "c"), 2)).toEqual({
      kind: "incomplete",
      confirmed: 2,
      replayed: 1,
    });
    expect(replayOutcome(resumption([]), shown("a", "b"), 1)).toEqual({
      kind: "incomplete",
      confirmed: 1,
      replayed: 0,
    });
  });

  it("never reports recovery the server did not confirm before the stream resumed", () => {
    for (const confirmed of [0, null]) {
      expect(replayOutcome(resumption(["c"]), shown("a", "b", "c"), confirmed)).toEqual({
        kind: "incomplete",
        confirmed: 0,
        replayed: 1,
      });
    }
  });

  it.each([
    ["a full replay", ["a", "b", "c"], shown("a", "b", "c")],
    ["repeated evidence", ["c", "c"], shown("a", "b", "c")],
    ["evidence shown out of order", ["c", "d"], shown("a", "b", "d", "c")],
    ["evidence not shown", ["c"], shown("a", "b")],
  ])("never claims a cursor replay for %s", (_, replayed, evidence) => {
    expect(replayOutcome(resumption(replayed), evidence, replayed.length)).toEqual({
      kind: "not_cursor_replay",
    });
  });

  it("reports a stream lost before its replay was complete", () => {
    expect(replayOutcome(resumption(["c"], "lost"), shown("a", "b", "c"), 1)).toEqual({
      kind: "stream_lost",
    });
  });
});

describe("connectionDetail", () => {
  it("calls the connection restored only while it is live", () => {
    expect(connectionDetail("live")).toBe("Live connection restored");
    for (const connection of ["connecting", "reconnecting", "stopped", "ended"] as const) {
      expect(connectionDetail(connection)).not.toContain("restored");
    }
  });
});
