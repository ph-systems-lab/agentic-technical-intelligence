import { CircleAlert } from "lucide-react";
import { useEffect, useState, type Ref } from "react";
import { LoadingState } from "../components/LoadingState";
import { Button } from "../components/ui/button";
import { ApiError } from "../lib/api";
import { cn } from "../lib/cn";
import {
  CUSTOMER_SEARCH_LIMIT,
  CUSTOMER_SEARCH_MAX_LENGTH,
  searchCustomers,
  type CustomerDirectoryEntry,
} from "./customers";

/** How long typing must pause before the customers are searched. */
const SEARCH_DELAY_MS = 250;

type SearchResult =
  | { key: string; status: "loaded"; customers: CustomerDirectoryEntry[] }
  | { key: string; status: "error" };

/** Searches for `query` after typing pauses; `attempt` changes to search again. */
function useCustomerSearch(query: string, attempt: number) {
  const key = `${attempt}:${query}`;
  const [result, setResult] = useState<SearchResult | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(
      () => {
        searchCustomers(query, controller.signal).then(
          (customers) => setResult({ key, status: "loaded", customers }),
          (error: unknown) => {
            // A 401 ends the session, which sends the engineer to the login page.
            if (controller.signal.aborted || (error instanceof ApiError && error.status === 401)) {
              return;
            }
            console.error("Searching customers failed", error);
            setResult({ key, status: "error" });
          },
        );
      },
      query ? SEARCH_DELAY_MS : 0,
    );
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [key, query]);

  // A result for an earlier query or attempt means the current one is still loading.
  return result?.key === key ? result : null;
}

function customerLabel(customer: CustomerDirectoryEntry): string {
  return `${customer.name} (${customer.reference})`;
}

interface CustomerOptionsProps {
  customers: CustomerDirectoryEntry[];
  query: string;
  selected: CustomerDirectoryEntry | null;
  onSelect: (customer: CustomerDirectoryEntry) => void;
}

function CustomerOptions({ customers, query, selected, onSelect }: CustomerOptionsProps) {
  if (customers.length === 0) {
    return (
      <p className="py-3 text-muted">
        {query ? "No accessible customers match your search." : "No customers are assigned to you."}
      </p>
    );
  }
  return (
    <>
      <ul aria-label="Customers" className="flex flex-col gap-1">
        {customers.map((customer) => {
          const checked = customer.customer_id === selected?.customer_id;
          return (
            <li key={customer.customer_id}>
              <label
                className={cn(
                  "flex cursor-pointer items-center gap-3 rounded-md px-3 py-2 transition-colors",
                  checked ? "bg-elevated" : "hover:bg-elevated",
                )}
              >
                <input
                  type="radio"
                  name="customer"
                  value={customer.customer_id}
                  checked={checked}
                  onChange={() => onSelect(customer)}
                  className="accent-accent"
                />
                <span className="font-medium">{customer.name}</span>
                <span className="text-muted">{customer.reference}</span>
              </label>
            </li>
          );
        })}
      </ul>
      {customers.length >= CUSTOMER_SEARCH_LIMIT && (
        <p className="mt-2 text-muted">
          Showing the first {CUSTOMER_SEARCH_LIMIT} customers. Refine your search to find others.
        </p>
      )}
    </>
  );
}

function SearchError({ onRetry }: { onRetry: () => void }) {
  return (
    <div role="alert" className="flex flex-wrap items-center gap-3 py-3">
      <CircleAlert aria-hidden="true" className="size-4 text-danger" />
      <span>Customers could not be loaded.</span>
      <Button onClick={onRetry}>Try again</Button>
    </div>
  );
}

interface CustomerPickerProps {
  selected: CustomerDirectoryEntry | null;
  onSelect: (customer: CustomerDirectoryEntry) => void;
  /** Validation message shown when no valid customer is selected. */
  error?: string;
  /** Changes to search again, for example after the API rejected access to a customer. */
  refreshKey: number;
  searchRef?: Ref<HTMLInputElement>;
}

/**
 * Searches and selects one of the customers the engineer may access. Only customers returned by
 * the API can be selected.
 */
export function CustomerPicker({
  selected,
  onSelect,
  error,
  refreshKey,
  searchRef,
}: CustomerPickerProps) {
  const [query, setQuery] = useState("");
  const [retries, setRetries] = useState(0);
  const trimmedQuery = query.trim();
  const result = useCustomerSearch(trimmedQuery, refreshKey + retries);
  const errorId = "customer-error";

  return (
    <fieldset
      aria-describedby={error ? errorId : undefined}
      className="flex min-w-0 flex-col gap-2"
    >
      <legend className="mb-2 text-base font-medium">Customer</legend>
      <p className="text-muted">
        {selected ? `Selected: ${customerLabel(selected)}` : "No customer selected."}
      </p>
      <input
        ref={searchRef}
        type="search"
        aria-label="Search customers"
        placeholder="Search by name or reference"
        value={query}
        maxLength={CUSTOMER_SEARCH_MAX_LENGTH}
        aria-invalid={error ? true : undefined}
        aria-describedby={error ? errorId : undefined}
        onChange={(event) => setQuery(event.target.value)}
        className="h-9 rounded-md border border-border bg-panel px-3 placeholder:text-muted"
      />
      {error && (
        <p id={errorId} className="text-danger">
          {error}
        </p>
      )}
      {result === null && <LoadingState label="Loading customers…" />}
      {result?.status === "error" && (
        <SearchError onRetry={() => setRetries((value) => value + 1)} />
      )}
      {result?.status === "loaded" && (
        <CustomerOptions
          customers={result.customers}
          query={trimmedQuery}
          selected={selected}
          onSelect={onSelect}
        />
      )}
    </fieldset>
  );
}
