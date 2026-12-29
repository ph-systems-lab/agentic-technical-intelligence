import { CircleUserRound, Layers } from "lucide-react";
import { Fragment } from "react";
import { Link, useLocation } from "react-router";
import { useDemoAccess } from "../../demo/access";
import { cn } from "../../lib/cn";
import { engineerName, useSession } from "../../session/session";
import { LogoutButton } from "./LogoutButton";
import { visibleNavItems } from "./navigation";

const ROW_CLASSES = "flex w-full items-center gap-2.5 rounded-md px-2.5 py-1.5";

function EngineerIdentity() {
  const { state } = useSession();
  if (state.status !== "authenticated") {
    return null;
  }
  const { engineer } = state.session;
  const name = engineerName(engineer);
  return (
    <div className={cn(ROW_CLASSES, "items-start")}>
      <CircleUserRound aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-muted" />
      <div className="min-w-0">
        <p className="truncate" title={name}>
          {name}
        </p>
        {/* Every signed-in user is an engineer; `/auth/me` does not return finer roles. */}
        <p className="text-xs text-muted">Engineer</p>
      </div>
    </div>
  );
}

/** Persistent left sidebar shown on medium and larger screens. */
export function Sidebar() {
  const { pathname } = useLocation();
  const { access: demoAccess } = useDemoAccess();

  return (
    <aside className="hidden w-60 shrink-0 flex-col border-r border-border bg-sidebar md:flex">
      <Link to="/investigations" className="flex items-center gap-2.5 px-5 py-5 font-semibold">
        <Layers aria-hidden="true" className="size-5" />
        Technical Intelligence
      </Link>

      <nav aria-label="Main" className="flex flex-col gap-0.5 px-3">
        {visibleNavItems(demoAccess).map(
          ({ label, to, icon: Icon, iconStrokeWidth, iconClassName, isActive, dividerBefore }) => {
            const active = isActive(pathname);
            return (
              <Fragment key={to}>
                {dividerBefore && (
                  <div aria-hidden="true" className="my-2 border-t border-border" />
                )}
                <Link
                  to={to}
                  aria-current={active ? "page" : undefined}
                  className={cn(
                    ROW_CLASSES,
                    "text-muted transition-colors hover:bg-elevated hover:text-foreground",
                    active && "bg-elevated text-foreground",
                  )}
                >
                  <Icon
                    aria-hidden="true"
                    className={cn("size-4", iconClassName)}
                    strokeWidth={iconStrokeWidth}
                  />
                  {label}
                </Link>
              </Fragment>
            );
          },
        )}
      </nav>

      <div className="mt-auto flex flex-col gap-0.5 border-t border-border px-3 py-3">
        <EngineerIdentity />
        <LogoutButton showLabel className={cn(ROW_CLASSES, "hover:bg-elevated")} />
      </div>
    </aside>
  );
}
