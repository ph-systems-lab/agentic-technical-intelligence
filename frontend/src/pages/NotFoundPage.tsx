import { Link } from "react-router";
import { PageContainer } from "../components/layout/PageContainer";
import { buttonClasses } from "../components/ui/button-classes";
import { PageHeader } from "../components/ui/page-header";

export default function NotFoundPage() {
  return (
    <PageContainer>
      <PageHeader title="Page not found" description="The page you requested does not exist." />
      <Link to="/investigations" className={buttonClasses("secondary")}>
        Go to investigations
      </Link>
    </PageContainer>
  );
}
