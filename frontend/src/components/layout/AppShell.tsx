import { Suspense } from "react";
import { Outlet } from "react-router";
import { DemoAccessProvider } from "../../demo/DemoAccessProvider";
import { LoadingState } from "../LoadingState";
import { MobileHeader } from "./MobileHeader";
import { Sidebar } from "./Sidebar";

/** Application shell: persistent sidebar and a main area that renders the current route. */
export function AppShell() {
  return (
    <DemoAccessProvider>
      <div className="flex h-full flex-col md:flex-row">
        <Sidebar />
        <MobileHeader />
        <main className="min-h-0 min-w-0 flex-1 overflow-y-auto">
          <Suspense fallback={<LoadingState />}>
            <Outlet />
          </Suspense>
        </main>
      </div>
    </DemoAccessProvider>
  );
}
