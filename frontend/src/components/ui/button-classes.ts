import { cn } from "../../lib/cn";

export type ButtonVariant = "primary" | "secondary" | "ghost";

const variantClasses: Record<ButtonVariant, string> = {
  primary: "bg-accent text-white not-disabled:hover:bg-accent-hover",
  secondary: "border border-border bg-elevated text-foreground not-disabled:hover:bg-border",
  ghost: "text-muted not-disabled:hover:bg-elevated not-disabled:hover:text-foreground",
};

/**
 * Returns button classes so links can share the button styling without a wrapper component.
 */
export function buttonClasses(variant: ButtonVariant = "secondary", className?: string): string {
  return cn(
    "inline-flex h-8 items-center justify-center gap-1.5 rounded-md px-3 text-sm font-medium",
    // Disabled buttons keep receiving the pointer so that they show the not-allowed cursor; the
    // variants' hover styles apply only while enabled.
    "transition-colors disabled:opacity-50",
    variantClasses[variant],
    className,
  );
}
