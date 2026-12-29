import { Meh, ThumbsDown, ThumbsUp, type LucideIcon } from "lucide-react";
import { useEffect, useId, useState } from "react";
import { ApiError } from "../lib/api";
import { cn } from "../lib/cn";
import { useSession } from "../session/session";
import { getFeedback, pendingRating, saveFeedback, type FeedbackRating } from "./feedback";

const RATINGS: readonly { value: FeedbackRating; label: string; icon: LucideIcon }[] = [
  { value: "correct", label: "Correct", icon: ThumbsUp },
  { value: "partially_correct", label: "Partially correct", icon: Meh },
  { value: "incorrect", label: "Incorrect", icon: ThumbsDown },
];

type Problem = "load" | "save" | null;

const PROBLEM_MESSAGES: Record<Exclude<Problem, null>, string> = {
  load: "Your rating could not be loaded.",
  save: "Your rating could not be saved. Try again.",
};

/** Whether a failed request ended the session; the session then returns to the login page. */
function endedSession(error: unknown): boolean {
  return error instanceof ApiError && error.status === 401;
}

/**
 * The engineer's accuracy rating of a completed investigation: three buttons, each of which saves
 * its rating with one click and replaces any earlier rating. The saved rating is loaded first and
 * shown as selected. While a rating is loading or saving, further clicks are ignored, so ratings are
 * saved one at a time in the order chosen, including across leaving and returning to the
 * investigation: a save still in progress is shown and waited for, and the rating the server kept is
 * then loaded. After a failed save, which the server may still have stored, the stored rating is
 * read again and shown.
 */
export function RateAccuracy({ investigationId }: { investigationId: string }) {
  const { state } = useSession();
  const csrfToken = state.status === "authenticated" ? state.session.csrf_token : null;
  const labelId = useId();
  const [loading, setLoading] = useState(true);
  const [saved, setSaved] = useState<FeedbackRating | null>(null);
  // A save started before this investigation was last left may still be in progress.
  const [saving, setSaving] = useState(() => pendingRating(investigationId));
  const [problem, setProblem] = useState<Problem>(null);

  useEffect(() => {
    const controller = new AbortController();
    getFeedback(investigationId, controller.signal)
      .then((feedback) => setSaved(feedback?.rating ?? null))
      .catch((error: unknown) => {
        if (!controller.signal.aborted && !endedSession(error)) {
          setProblem("load");
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
          setSaving(null);
        }
      });
    return () => controller.abort();
  }, [investigationId]);

  const busy = loading || saving !== null;

  async function rate(rating: FeedbackRating) {
    if (busy || csrfToken === null || rating === saved) {
      return;
    }
    setSaving(rating);
    setProblem(null);
    try {
      const feedback = await saveFeedback(investigationId, rating, csrfToken);
      setSaved(feedback.rating);
    } catch (error: unknown) {
      if (!endedSession(error)) {
        await reconcileFailedSave(rating);
      }
    } finally {
      setSaving(null);
    }
  }

  /** Shows the rating the server kept after a failed save; it may have stored the save anyway. */
  async function reconcileFailedSave(rating: FeedbackRating) {
    try {
      const stored = (await getFeedback(investigationId))?.rating ?? null;
      setSaved(stored);
      if (stored !== rating) {
        setProblem("save");
      }
    } catch {
      setProblem("save");
    }
  }

  const selected = saving ?? saved;
  return (
    <div className="flex flex-wrap items-center justify-end gap-x-3 gap-y-1 pb-1.5">
      {problem && (
        <p role="alert" className="text-sm text-danger">
          {PROBLEM_MESSAGES[problem]}
        </p>
      )}
      <div
        role="group"
        aria-labelledby={labelId}
        aria-busy={busy}
        className="flex items-center gap-2"
      >
        <span id={labelId} className="text-sm text-muted">
          Rate accuracy:
        </span>
        {RATINGS.map(({ value, label, icon: Icon }) => (
          <button
            key={value}
            type="button"
            aria-label={label}
            title={label}
            aria-pressed={selected === value}
            // Not `disabled`, which would drop the keyboard focus from the clicked button.
            aria-disabled={busy}
            onClick={() => void rate(value)}
            className={cn(
              "inline-flex size-8 items-center justify-center rounded-md border transition-colors",
              selected === value
                ? "border-accent bg-accent/15 text-accent"
                : "border-border text-muted",
              busy && "cursor-default",
              !busy && selected !== value && "hover:bg-elevated hover:text-foreground",
            )}
          >
            <Icon aria-hidden="true" className="size-4" />
          </button>
        ))}
      </div>
    </div>
  );
}
