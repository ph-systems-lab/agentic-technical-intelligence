import { lazy } from "react";
import { Navigate, Outlet, type RouteObject } from "react-router";
import { AppShell } from "./components/layout/AppShell";
import { RouteError } from "./components/RouteError";
import LoginPage from "./pages/LoginPage";
import { RequireSession } from "./session/RequireSession";
import { SessionProvider } from "./session/SessionProvider";

// Pages load lazily; AppShell shows a loading state while one loads. This module only defines
// routes, so Fast Refresh does not apply to it.
/* eslint-disable react-refresh/only-export-components */
const InvestigationsPage = lazy(() => import("./pages/InvestigationsPage"));
const NewInvestigationPage = lazy(() => import("./pages/NewInvestigationPage"));
const InvestigationDetailPage = lazy(() => import("./pages/InvestigationDetailPage"));
const DemoModePage = lazy(() => import("./pages/DemoModePage"));
const AiInvestigationDemoPage = lazy(() => import("./pages/AiInvestigationDemoPage"));
const CustomerIsolationDemoPage = lazy(() => import("./pages/CustomerIsolationDemoPage"));
const NotFoundPage = lazy(() => import("./pages/NotFoundPage"));
/* eslint-enable react-refresh/only-export-components */

/**
 * Application routes. Every route except the login page requires a session. The outer error
 * boundary catches failures in the shell itself; the inner one keeps the sidebar visible when a
 * page fails.
 */
export const routes: RouteObject[] = [
  {
    element: (
      <SessionProvider>
        <Outlet />
      </SessionProvider>
    ),
    errorElement: <RouteError />,
    children: [
      { path: "/login", element: <LoginPage /> },
      {
        path: "/",
        element: (
          <RequireSession>
            <AppShell />
          </RequireSession>
        ),
        errorElement: <RouteError />,
        children: [
          {
            errorElement: <RouteError />,
            children: [
              { index: true, element: <Navigate to="/investigations" replace /> },
              { path: "investigations", element: <InvestigationsPage /> },
              { path: "investigations/new", element: <NewInvestigationPage /> },
              { path: "investigations/:investigationId", element: <InvestigationDetailPage /> },
              { path: "demo", element: <DemoModePage /> },
              { path: "demo/ai-investigation", element: <AiInvestigationDemoPage /> },
              { path: "demo/customer-isolation", element: <CustomerIsolationDemoPage /> },
              { path: "*", element: <NotFoundPage /> },
            ],
          },
        ],
      },
    ],
  },
];
