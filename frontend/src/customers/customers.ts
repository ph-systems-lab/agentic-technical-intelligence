import { apiRequest } from "../lib/api";

/** A customer the engineer may investigate, as listed by `GET /customers`. */
export interface CustomerDirectoryEntry {
  customer_id: string;
  reference: string;
  name: string;
}

/** The longest search text the API accepts; the same as the longest customer reference. */
export const CUSTOMER_SEARCH_MAX_LENGTH = 100;

/** The number of customers requested per search; the API's default page size. */
export const CUSTOMER_SEARCH_LIMIT = 20;

/**
 * Searches the customers the engineer may currently access. The API decides which customers are
 * accessible; the browser does not filter by customer access.
 *
 * @param query Text the customer's reference or name must contain, or empty to list all.
 * @param signal Aborts the request.
 */
export function searchCustomers(
  query: string,
  signal?: AbortSignal,
): Promise<CustomerDirectoryEntry[]> {
  const params = new URLSearchParams({ limit: String(CUSTOMER_SEARCH_LIMIT) });
  if (query) {
    params.set("q", query);
  }
  return apiRequest<CustomerDirectoryEntry[]>(`/customers?${params}`, { signal });
}
