import { Check, Info, ListOrdered, TriangleAlert } from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router";
import { cn } from "../lib/cn";
import {
  evidenceAnchor,
  evidenceLabel,
  numberEvidence,
  resolveCitations,
  unavailableLabel,
  type EvidenceNumbers,
} from "./evidence";
import type { Confidence, Diagnosis, Finding, ValidationOutcome } from "./investigations";
import { ReviewUnavailableNotice } from "./ReviewUnavailableNotice";

/** Indigo for high confidence, neutral for moderate, and amber when the evidence is weak. */
const CONFIDENCE_CLASSES: Record<Confidence, string> = {
  high: "border-accent/50 bg-accent/15 text-foreground",
  moderate: "border-border bg-elevated text-foreground",
  low: "border-warning/50 text-warning",
  insufficient_evidence: "border-warning/50 text-warning",
};

const BADGE_CLASSES =
  "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-medium";

/**
 * Links the root cause to the evidence it cites. A reference the API did not return as supporting
 * evidence is counted and marked unavailable rather than dropped, so the diagnosis never appears
 * better supported than the evidence shown. The API only returns this investigation's and
 * customer's evidence, so unavailable references are neither linked nor identified.
 *
 * Each citation links to the evidence's URL fragment, which opens it on the Findings & Evidence
 * tab, also when the link is opened in a new tab. Citations are inline elements separated by
 * spaces so a long group wraps with the text.
 */
function Citations({ finding, numbers }: { finding: Finding; numbers: EvidenceNumbers }) {
  const { total, cited, unavailable } = resolveCitations(finding.evidence_ids, numbers);
  return (
    <>
      {cited.map(({ number, evidence }) => (
        <span key={evidence.id}>
          {" "}
          <Link
            to={`#${evidenceAnchor(evidence.id)}`}
            aria-label={evidenceLabel(number, evidence)}
            className="inline-block rounded bg-accent/15 px-1.5 text-xs font-medium text-accent-hover hover:text-foreground"
          >
            {number}
          </Link>
        </span>
      ))}
      {unavailable > 0 && (
        <span>
          {" "}
          <span className="inline-block rounded border border-dashed border-warning/50 px-1.5 text-xs text-warning">
            {unavailableLabel(unavailable, total)}
          </span>
        </span>
      )}
    </>
  );
}

function Card({ title, icon, children }: { title: string; icon: ReactNode; children: ReactNode }) {
  return (
    <section
      aria-label={title}
      className="flex flex-col gap-3 rounded-lg border border-border bg-panel p-5"
    >
      <h2 className="flex items-center gap-2 text-base font-semibold">
        {icon}
        {title}
      </h2>
      {children}
    </section>
  );
}

function Escalation({ diagnosis }: { diagnosis: Diagnosis }) {
  if (!diagnosis.escalation.recommended) {
    return (
      <span className={cn(BADGE_CLASSES, "border-border bg-elevated text-foreground")}>
        <Check aria-hidden="true" className="size-3.5" />
        Not required
      </span>
    );
  }
  return (
    <span className={cn(BADGE_CLASSES, "border-warning/50 text-warning")}>
      <TriangleAlert aria-hidden="true" className="size-3.5" />
      Recommended
    </span>
  );
}

function DiagnosisCard({ diagnosis, numbers }: { diagnosis: Diagnosis; numbers: EvidenceNumbers }) {
  const { root_cause: rootCause, escalation } = diagnosis;
  return (
    <section
      aria-labelledby="diagnosis-heading"
      className="flex flex-col gap-5 rounded-lg border border-border bg-panel p-5 md:flex-row"
    >
      <div className="flex min-w-0 flex-1 flex-col gap-3">
        <h2 id="diagnosis-heading" className="text-base font-semibold">
          Diagnosis
        </h2>
        <p className="text-base leading-relaxed">
          {rootCause ? (
            <>
              {rootCause.statement}
              <Citations finding={rootCause} numbers={numbers} />
            </>
          ) : (
            "No root cause could be established from the available evidence."
          )}
        </p>
        {escalation.recommended && escalation.reason && (
          <div className="flex gap-2 rounded-md border border-warning/40 px-3 py-2">
            <TriangleAlert aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-warning" />
            <p>
              <span className="font-medium">Escalation recommended.</span> {escalation.reason}
            </p>
          </div>
        )}
      </div>
      <dl className="flex shrink-0 flex-wrap gap-x-8 gap-y-4 border-border md:w-44 md:flex-col md:border-l md:pl-5">
        <div className="flex flex-col items-start gap-1.5">
          <dt className="text-muted">Confidence</dt>
          <dd className={cn(BADGE_CLASSES, CONFIDENCE_CLASSES[diagnosis.confidence])}>
            {diagnosis.confidence_label}
          </dd>
        </div>
        <div className="flex flex-col items-start gap-1.5">
          <dt className="text-muted">Escalation</dt>
          <dd>
            <Escalation diagnosis={diagnosis} />
          </dd>
        </div>
      </dl>
    </section>
  );
}

function NextSteps({ steps }: { steps: string[] }) {
  return (
    <Card
      title="Recommended next steps"
      icon={<ListOrdered aria-hidden="true" className="size-4 text-accent" />}
    >
      {steps.length === 0 ? (
        <p className="text-muted">No next steps were recommended.</p>
      ) : (
        <ol className="flex flex-col gap-3">
          {steps.map((step, index) => (
            <li key={index} className="flex gap-3">
              <span
                aria-hidden="true"
                className="flex size-6 shrink-0 items-center justify-center rounded-full bg-accent text-xs font-semibold text-white"
              >
                {index + 1}
              </span>
              <span className="pt-0.5">{step}</span>
            </li>
          ))}
        </ol>
      )}
    </Card>
  );
}

function Limitations({ limitations }: { limitations: string[] }) {
  return (
    <Card title="Limitations" icon={<Info aria-hidden="true" className="size-4 text-muted" />}>
      {limitations.length === 0 ? (
        <p className="text-muted">No limitations were reported.</p>
      ) : (
        <ul className="flex list-disc flex-col gap-2 pl-5 marker:text-muted">
          {limitations.map((limitation, index) => (
            <li key={index}>{limitation}</li>
          ))}
        </ul>
      )}
    </Card>
  );
}

/**
 * The quick answer of a completed investigation: its diagnosis, qualitative confidence, escalation,
 * recommended next steps, and limitations. A diagnosis that semantic validation could not judge is
 * disclosed above it as not independently reviewed. Findings and evidence are on the Findings & Evidence tab; the root
 * cause's citations open the cited evidence there. Next steps are recommendations, never actions
 * that were taken.
 */
export function DiagnosisOverview({
  diagnosis,
  validationOutcome,
}: {
  diagnosis: Diagnosis;
  validationOutcome: ValidationOutcome | null;
}) {
  const numbers = numberEvidence(diagnosis.supporting_evidence);
  // Statements can hold long identifiers without spaces.
  return (
    <div className="flex flex-col gap-4 wrap-anywhere">
      {validationOutcome === "unavailable" && <ReviewUnavailableNotice />}
      <DiagnosisCard diagnosis={diagnosis} numbers={numbers} />
      <div className="grid gap-4 md:grid-cols-2">
        <NextSteps steps={diagnosis.next_steps} />
        <Limitations limitations={diagnosis.limitations} />
      </div>
    </div>
  );
}
