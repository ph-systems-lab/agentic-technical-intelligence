import { CirclePlay, Plus, Search, type LucideIcon } from "lucide-react";
import type { DemoAccess } from "../../demo/access";

export interface NavItem {
  label: string;
  to: string;
  icon: LucideIcon;
  /** Stroke width of the icon, when it differs from the icons' default of 2. */
  iconStrokeWidth?: number;
  /** Extra classes for the icon, such as a color that differs from the item's text. */
  iconClassName?: string;
  /** Whether the item is active for the current path. */
  isActive: (pathname: string) => boolean;
  /** Shown only to engineers who may use Demo Mode. */
  requiresDemoAccess?: boolean;
  /** Separated from the items before it by a divider in the sidebar. */
  dividerBefore?: boolean;
}

export const NEW_INVESTIGATION_PATH = "/investigations/new";
export const DEMO_MODE_PATH = "/demo";

/** Whether a path is the Demo Mode page or one of its subpages. */
export function isDemoModePath(pathname: string): boolean {
  return pathname === DEMO_MODE_PATH || pathname.startsWith(`${DEMO_MODE_PATH}/`);
}

export const navItems: NavItem[] = [
  {
    label: "Investigations",
    to: "/investigations",
    icon: Search,
    isActive: (pathname) =>
      pathname.startsWith("/investigations") && !pathname.startsWith(NEW_INVESTIGATION_PATH),
  },
  {
    label: "New investigation",
    to: NEW_INVESTIGATION_PATH,
    icon: Plus,
    isActive: (pathname) => pathname.startsWith(NEW_INVESTIGATION_PATH),
  },
  {
    label: "Demo mode",
    to: DEMO_MODE_PATH,
    icon: CirclePlay,
    // Slightly heavier, as in the approved investigation wireframes, so the thin circle reads as
    // clearly as the other icons.
    iconStrokeWidth: 2.5,
    iconClassName: "text-accent",
    isActive: isDemoModePath,
    requiresDemoAccess: true,
    dividerBefore: true,
  },
];

/** Returns the navigation items to show for the engineer's Demo Mode access. */
export function visibleNavItems(demoAccess: DemoAccess): NavItem[] {
  return navItems.filter((item) => !item.requiresDemoAccess || demoAccess === "available");
}
