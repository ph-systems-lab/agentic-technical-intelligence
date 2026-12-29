import { LogOut } from "lucide-react";
import { useState } from "react";
import { cn } from "../../lib/cn";
import { useSession } from "../../session/session";

interface LogoutButtonProps {
  className?: string;
  /** Shows the label next to the icon instead of only to screen readers. */
  showLabel?: boolean;
}

/** Ends the session; the route guard then shows the login page. */
export function LogoutButton({ className, showLabel = false }: LogoutButtonProps) {
  const { logout } = useSession();
  const [pending, setPending] = useState(false);
  const [failed, setFailed] = useState(false);

  async function handleClick() {
    setPending(true);
    setFailed(false);
    try {
      await logout();
    } catch (error) {
      console.error("Logout failed", error);
      setFailed(true);
      setPending(false);
    }
  }

  const label = failed ? "Log out failed, try again" : "Log out";
  return (
    <button
      type="button"
      onClick={handleClick}
      disabled={pending}
      title={showLabel ? undefined : label}
      className={cn(
        "rounded-md p-1 text-muted hover:text-foreground disabled:opacity-50",
        failed && "text-danger",
        className,
      )}
    >
      <LogOut aria-hidden="true" className="size-4 shrink-0" />
      <span className={cn(!showLabel && "sr-only")} aria-live="polite">
        {label}
      </span>
    </button>
  );
}
