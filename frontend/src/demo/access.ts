import { createContext, useContext } from "react";
import { ApiError, apiRequest } from "../lib/api";

/**
 * Whether the engineer may use Demo Mode, as decided by the API for every demo request:
 * `available` for a demo operator while Demo Mode is enabled, `forbidden` for other engineers,
 * `disabled` when the environment does not enable Demo Mode, and `error` when it could not be
 * checked. The browser only uses it to decide what to show; it is not a security boundary.
 */
export type DemoAccess = "loading" | "available" | "forbidden" | "disabled" | "error";

export interface DemoAccessContextValue {
  access: DemoAccess;
  /** Checks access again, for example after the check failed. */
  retry: () => void;
}

export const DemoAccessContext = createContext<DemoAccessContextValue | null>(null);

/** Returns the engineer's Demo Mode access; must be used inside `DemoAccessProvider`. */
export function useDemoAccess(): DemoAccessContextValue {
  const value = useContext(DemoAccessContext);
  if (!value) {
    throw new Error("useDemoAccess must be used inside DemoAccessProvider");
  }
  return value;
}

/**
 * Asks the API whether the engineer may use Demo Mode.
 *
 * @throws {ApiError} When the API fails for a reason other than denying Demo Mode.
 */
export async function fetchDemoAccess(signal?: AbortSignal): Promise<DemoAccess> {
  try {
    await apiRequest("/demo/access", { signal });
    return "available";
  } catch (error) {
    if (error instanceof ApiError && error.status === 403) {
      return "forbidden";
    }
    if (error instanceof ApiError && error.status === 404) {
      return "disabled";
    }
    throw error;
  }
}
