import { Layers } from "lucide-react";
import { Link, useLocation } from "react-router";
import { useDemoAccess } from "../../demo/access";
import { cn } from "../../lib/cn";
import { LogoutButton } from "./LogoutButton";
import { visibleNavItems } from "./navigation";

/** Compact top navigation that replaces the sidebar on small screens. */
export function MobileHeader() {
  const { pathname } = useLocation();
  const { access: demoAccess } = useDemoAccess();

  return (
    <header className="flex items-center justify-between border-b border-border bg-sidebar px-4 py-3 md:hidden">
      <Link to="/investigations" className="flex items-center gap-2 font-medium">
        <Layers aria-hidden="true" className="size-4 text-muted" />
        ATI
      </Link>
      <nav aria-label="Main" className="flex gap-1">
        {visibleNavItems(demoAccess).map(
          ({ label, to, icon: Icon, iconStrokeWidth, iconClassName, isActive }) => {
            const active = isActive(pathname);
            return (
              <Link
                key={to}
                to={to}
                aria-current={active ? "page" : undefined}
                className={cn(
                  "rounded-md p-2 text-muted hover:bg-elevated hover:text-foreground",
                  active && "bg-elevated text-foreground",
                )}
              >
                <Icon
                  aria-hidden="true"
                  className={cn("size-4", iconClassName)}
                  strokeWidth={iconStrokeWidth}
                />
                <span className="sr-only">{label}</span>
              </Link>
            );
          },
        )}
        <LogoutButton className="p-2" />
      </nav>
    </header>
  );
}
