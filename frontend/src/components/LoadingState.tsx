import { Spinner } from "./ui/spinner";

export function LoadingState({ label = "Loading…" }: { label?: string }) {
  return (
    <div role="status" className="flex items-center gap-2 p-8 text-muted">
      <Spinner />
      <span>{label}</span>
    </div>
  );
}
