import { ChevronRight, CircleAlert, CirclePlay } from "lucide-react";
import { useRef, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router";
import { PageContainer } from "../components/layout/PageContainer";
import { Button } from "../components/ui/button";
import { buttonClasses } from "../components/ui/button-classes";
import { PageHeader } from "../components/ui/page-header";
import { Spinner } from "../components/ui/spinner";
import { CustomerPicker } from "../customers/CustomerPicker";
import type { CustomerDirectoryEntry } from "../customers/customers";
import {
  createInvestigation,
  investigationPath,
  PROBLEM_DESCRIPTION_MAX_LENGTH,
} from "../investigations/investigations";
import { ApiError } from "../lib/api";
import { useSession } from "../session/session";

interface FieldErrors {
  customer?: string;
  description?: string;
}

function validate(customer: CustomerDirectoryEntry | null, description: string): FieldErrors {
  const errors: FieldErrors = {};
  if (!customer) {
    errors.customer = "Select a customer.";
  }
  if (!description.trim()) {
    errors.description = "Describe the problem.";
  }
  return errors;
}

/** Explains why the API rejected the investigation, or `null` when nothing should be shown. */
function submissionErrorMessage(error: unknown): string | null {
  if (!(error instanceof ApiError)) {
    return "The investigation could not be started. Check your connection and try again.";
  }
  switch (error.status) {
    case 401:
      // The session has ended, which sends the engineer to the login page.
      return null;
    case 403:
      return "You no longer have access to this customer. Select another customer.";
    case 422:
      return "The investigation was rejected. Check the customer and problem description.";
    default:
      return "The investigation could not be started. Try again in a moment.";
  }
}

function SubmissionError({ message }: { message: string }) {
  return (
    <div role="alert" className="flex items-start gap-2 text-danger">
      <CircleAlert aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
      <span>{message}</span>
    </div>
  );
}

/** Starts an investigation for a customer the engineer selects from the customers they may access. */
export default function NewInvestigationPage() {
  const { state } = useSession();
  const navigate = useNavigate();
  const [customer, setCustomer] = useState<CustomerDirectoryEntry | null>(null);
  const [description, setDescription] = useState("");
  const [errors, setErrors] = useState<FieldErrors>({});
  const [submitting, setSubmitting] = useState(false);
  const [submissionError, setSubmissionError] = useState<string | null>(null);
  const [customerRefreshKey, setCustomerRefreshKey] = useState(0);
  const customerSearchRef = useRef<HTMLInputElement>(null);
  const descriptionRef = useRef<HTMLTextAreaElement>(null);

  function selectCustomer(selected: CustomerDirectoryEntry) {
    setCustomer(selected);
    setErrors((current) => ({ ...current, customer: undefined }));
  }

  function changeDescription(value: string) {
    setDescription(value);
    if (value.trim()) {
      setErrors((current) => ({ ...current, description: undefined }));
    }
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (submitting || state.status !== "authenticated") {
      return;
    }
    const fieldErrors = validate(customer, description);
    setErrors(fieldErrors);
    setSubmissionError(null);
    if (!customer || fieldErrors.description) {
      (fieldErrors.customer ? customerSearchRef : descriptionRef).current?.focus();
      return;
    }

    setSubmitting(true);
    try {
      const created = await createInvestigation(
        { customer_reference: customer.reference, problem_description: description.trim() },
        state.session.csrf_token,
      );
      navigate(investigationPath(created.id));
    } catch (error) {
      setSubmitting(false);
      if (error instanceof ApiError && error.status === 403) {
        // Access changed since the customers were listed; list them again.
        setCustomer(null);
        setCustomerRefreshKey((value) => value + 1);
      }
      const message = submissionErrorMessage(error);
      if (message) {
        console.error("Creating investigation failed", error);
        setSubmissionError(message);
      }
    }
  }

  return (
    <PageContainer>
      <PageHeader
        title="New investigation"
        description="Describe the customer issue to begin an investigation."
        breadcrumb={
          <nav aria-label="Breadcrumb" className="flex items-center gap-1.5">
            <Link to="/investigations" className="hover:text-foreground">
              Investigations
            </Link>
            <ChevronRight aria-hidden="true" className="size-3.5" />
            <span aria-current="page">New</span>
          </nav>
        }
      />
      <form noValidate onSubmit={handleSubmit} className="flex flex-col gap-8">
        <CustomerPicker
          selected={customer}
          onSelect={selectCustomer}
          error={errors.customer}
          refreshKey={customerRefreshKey}
          searchRef={customerSearchRef}
        />
        <div className="flex flex-col gap-2">
          <label htmlFor="problem-description" className="text-base font-medium">
            Problem description
          </label>
          <p id="problem-description-hint" className="text-muted">
            Describe the symptoms and when they started. Add any context that helps, such as error
            messages or affected integrations.
          </p>
          <textarea
            id="problem-description"
            ref={descriptionRef}
            rows={8}
            value={description}
            maxLength={PROBLEM_DESCRIPTION_MAX_LENGTH}
            placeholder="Customer reports HTTP 401 errors when calling the API since this morning…"
            aria-invalid={errors.description ? true : undefined}
            aria-describedby={
              errors.description
                ? "problem-description-hint problem-description-error"
                : "problem-description-hint"
            }
            onChange={(event) => changeDescription(event.target.value)}
            className="resize-y rounded-md border border-border bg-panel px-3 py-2 placeholder:text-muted"
          />
          {errors.description && (
            <p id="problem-description-error" className="text-danger">
              {errors.description}
            </p>
          )}
        </div>
        {submissionError && <SubmissionError message={submissionError} />}
        <div className="flex items-center justify-end gap-2">
          <Link to="/investigations" className={buttonClasses("ghost")}>
            Cancel
          </Link>
          <Button type="submit" variant="primary" disabled={submitting}>
            {submitting ? <Spinner /> : <CirclePlay aria-hidden="true" className="size-4" />}
            {submitting ? "Starting investigation…" : "Start investigation"}
          </Button>
        </div>
      </form>
    </PageContainer>
  );
}
