import type { ReactNode } from "react";

interface PageHeaderProps {
  title: string;
  description?: string;
  /** Breadcrumb or back link shown above the title. */
  breadcrumb?: ReactNode;
  /** Actions aligned to the right of the title. */
  actions?: ReactNode;
  /** Details such as status and customer shown below the title. */
  meta?: ReactNode;
}

export function PageHeader({ title, description, breadcrumb, actions, meta }: PageHeaderProps) {
  return (
    <header className="mb-8 flex flex-col gap-2">
      {breadcrumb && <div className="text-muted">{breadcrumb}</div>}
      <div className="flex items-center justify-between gap-4">
        <h1 className="min-w-0 text-2xl font-semibold tracking-tight wrap-anywhere">{title}</h1>
        {actions}
      </div>
      {description && <p className="text-muted">{description}</p>}
      {meta}
    </header>
  );
}
