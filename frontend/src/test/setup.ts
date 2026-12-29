import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";
import { FakeEventSource } from "./eventSource";

// Assigned directly rather than stubbed, so tests that unstub globals keep it.
globalThis.EventSource = FakeEventSource as unknown as typeof EventSource;

afterEach(() => {
  cleanup();
  localStorage.clear();
  FakeEventSource.reset();
});
