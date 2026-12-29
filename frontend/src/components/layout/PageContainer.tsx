import type { ReactNode } from "react";

/** Padded, width-limited content area used by single-column pages. */
export function PageContainer({ children }: { children: ReactNode }) {
  return <div className="mx-auto w-full max-w-4xl px-4 py-6 md:px-10 md:py-10">{children}</div>;
}
