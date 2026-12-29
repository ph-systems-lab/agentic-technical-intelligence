import { TriangleAlert } from "lucide-react";

/**
 * Discloses that a shown diagnosis could not be independently reviewed, because semantic validation
 * was unavailable. Shown with the diagnosis on every tab that presents it.
 */
export function ReviewUnavailableNotice() {
  return (
    <section
      aria-label="Review unavailable"
      className="flex gap-2 rounded-lg border border-warning/50 bg-panel px-4 py-3"
    >
      <TriangleAlert aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-warning" />
      <p>
        <span className="font-medium">Review unavailable.</span> The diagnosis could not be
        independently reviewed. Check the supporting evidence before relying on it.
      </p>
    </section>
  );
}
