/** Returns the ID of a tab; its panel uses `tabPanelId`. */
export function tabId(idPrefix: string, value: string): string {
  return `${idPrefix}-tab-${value}`;
}

/** Returns the ID of a tab's panel, which should be labelled by the tab. */
export function tabPanelId(idPrefix: string, value: string): string {
  return `${idPrefix}-panel-${value}`;
}
