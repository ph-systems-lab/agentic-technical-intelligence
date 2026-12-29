import { useRef, type KeyboardEvent } from "react";
import { cn } from "../../lib/cn";
import { tabId, tabPanelId } from "./tab-ids";

export interface TabItem<T extends string> {
  value: T;
  label: string;
  /** Value of the tab's `data-tour` attribute, for Demo Mode tours. */
  tour?: string;
}

const NEXT_INDEX: Record<string, (index: number, count: number) => number> = {
  ArrowRight: (index, count) => (index + 1) % count,
  ArrowLeft: (index, count) => (index - 1 + count) % count,
  Home: () => 0,
  End: (_, count) => count - 1,
};

interface TabListProps<T extends string> {
  label: string;
  idPrefix: string;
  tabs: readonly TabItem<T>[];
  value: T;
  onChange: (value: T) => void;
}

/**
 * A row of tabs following the WAI-ARIA tabs pattern: only the selected tab is in the tab order,
 * and arrow keys, Home, and End select and focus another tab. The caller renders every panel, with
 * `role="tabpanel"`, `id={tabPanelId(...)}`, `aria-labelledby={tabId(...)}`, and `tabIndex={0}` so
 * that Tab moves from the tabs into the panel, and hides the inactive ones with `hidden`.
 */
export function TabList<T extends string>({
  label,
  idPrefix,
  tabs,
  value,
  onChange,
}: TabListProps<T>) {
  const refs = useRef<(HTMLButtonElement | null)[]>([]);

  function handleKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const next = NEXT_INDEX[event.key];
    if (!next) {
      return;
    }
    event.preventDefault();
    const target = next(index, tabs.length);
    onChange(tabs[target].value);
    refs.current[target]?.focus();
  }

  return (
    <div role="tablist" aria-label={label} className="flex gap-1">
      {tabs.map((tab, index) => {
        const selected = tab.value === value;
        return (
          <button
            key={tab.value}
            ref={(element) => {
              refs.current[index] = element;
            }}
            type="button"
            role="tab"
            id={tabId(idPrefix, tab.value)}
            aria-selected={selected}
            aria-controls={tabPanelId(idPrefix, tab.value)}
            data-tour={tab.tour}
            tabIndex={selected ? 0 : -1}
            onClick={() => onChange(tab.value)}
            onKeyDown={(event) => handleKeyDown(event, index)}
            className={cn(
              "-mb-px border-b-2 px-3 py-2 font-medium transition-colors",
              selected
                ? "border-accent text-foreground"
                : "border-transparent text-muted hover:text-foreground",
            )}
          >
            {tab.label}
          </button>
        );
      })}
    </div>
  );
}
