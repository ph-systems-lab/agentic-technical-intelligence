import { CircleAlert } from "lucide-react";
import { useEffect } from "react";
import { isRouteErrorResponse, Link, useRouteError } from "react-router";
import { Button } from "./ui/button";
import { buttonClasses } from "./ui/button-classes";

/** Route error boundary: shows a recoverable error instead of a blank page. */
export function RouteError() {
  const error = useRouteError();
  const isNotFound = isRouteErrorResponse(error) && error.status === 404;

  useEffect(() => {
    if (!isNotFound) {
      console.error("Route failed to render", error);
    }
  }, [error, isNotFound]);

  return (
    <div role="alert" className="flex flex-col items-start gap-4 p-8">
      <div className="flex items-center gap-2 text-base font-medium">
        <CircleAlert aria-hidden="true" className="size-5 text-danger" />
        {isNotFound ? "Page not found" : "Something went wrong"}
      </div>
      <p className="text-muted">
        {isNotFound
          ? "The page you requested does not exist."
          : "This page could not be displayed. Try again, or return to the investigations."}
      </p>
      <div className="flex gap-2">
        {!isNotFound && <Button onClick={() => window.location.reload()}>Try again</Button>}
        <Link to="/investigations" className={buttonClasses("ghost")}>
          Go to investigations
        </Link>
      </div>
    </div>
  );
}
