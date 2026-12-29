/**
 * Minimal typed client for the platform API.
 *
 * Requests go to `/api`, which the Vite dev server forwards to the FastAPI server. The browser
 * authenticates with the backend's `HttpOnly` session cookie, so no token handling happens here.
 */

export const API_BASE_URL = "/api";

/** An unsuccessful API response. `detail` holds FastAPI's error detail when one was returned. */
export class ApiError extends Error {
  readonly status: number;
  readonly detail: unknown;

  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

type UnauthorizedListener = () => void;

const unauthorizedListeners = new Set<UnauthorizedListener>();

/**
 * Registers a listener that runs whenever the API rejects a request with `401`, for example
 * because the session expired or was logged out elsewhere.
 *
 * @returns A function that removes the listener.
 */
export function onUnauthorized(listener: UnauthorizedListener): () => void {
  unauthorizedListeners.add(listener);
  return () => {
    unauthorizedListeners.delete(listener);
  };
}

/**
 * Notifies the `onUnauthorized` listeners, for a request sent without `apiRequest` that the API
 * rejected with `401`.
 */
export function notifyUnauthorized(): void {
  unauthorizedListeners.forEach((listener) => listener());
}

export interface ApiRequestOptions {
  method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  /** JSON-serializable request body. */
  body?: unknown;
  /** CSRF token from `GET /auth/me`, required by the API for state-changing requests. */
  csrfToken?: string;
  signal?: AbortSignal;
  /** Called with a successful response before its body is read, for example to read a header. */
  onResponse?: (response: Response) => void;
}

/**
 * Sends a request to the API and returns the parsed JSON response.
 *
 * @param path API path starting with `/`, such as `/investigations`.
 * @param options Method, JSON body, CSRF token, and abort signal.
 * @returns The parsed response body, or `undefined` for `204 No Content`.
 * @throws {ApiError} When the API responds with a non-2xx status. A `401` also notifies the
 *   `onUnauthorized` listeners.
 */
export async function apiRequest<T>(path: string, options: ApiRequestOptions = {}): Promise<T> {
  const { method = "GET", body, csrfToken, signal, onResponse } = options;
  const headers: Record<string, string> = { Accept: "application/json" };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  if (csrfToken) {
    headers["X-CSRF-Token"] = csrfToken;
  }

  const response = await fetch(`${API_BASE_URL}${path}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
    credentials: "same-origin",
    signal,
  });

  if (!response.ok) {
    const detail = await readErrorDetail(response);
    if (response.status === 401) {
      notifyUnauthorized();
    }
    throw new ApiError(response.status, `${method} ${path} failed with ${response.status}`, detail);
  }
  onResponse?.(response);
  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

async function readErrorDetail(response: Response): Promise<unknown> {
  try {
    const payload: unknown = await response.json();
    if (payload && typeof payload === "object" && "detail" in payload) {
      return payload.detail;
    }
    return payload;
  } catch {
    return undefined;
  }
}
