import uuid

import seed_demo_engineers
import seed_synthetic

from agentic_technical_intelligence.demo.data_origin import (
    DEMO_OIDC_ISSUER,
    SYNTHETIC_SEED_ID_NAMESPACE,
    DataOrigin,
    data_origin,
    synthetic_customer_id,
)

OTHER_ISSUER = "https://idp.example.test/realms/support"


def test_seed_scripts_create_the_records_the_application_recognizes() -> None:
    assert seed_synthetic.SEED_ID_NAMESPACE == SYNTHETIC_SEED_ID_NAMESPACE
    assert seed_synthetic.synthetic_customer_id("CUST-2001") == synthetic_customer_id("CUST-2001")
    assert seed_demo_engineers.DEMO_ISSUER == DEMO_OIDC_ISSUER


def test_customer_with_its_synthetic_id_is_synthetic_whoever_records_the_data() -> None:
    customer_id = synthetic_customer_id("CUST-2001")

    assert data_origin(customer_id, "CUST-2001", OTHER_ISSUER) == DataOrigin.SYNTHETIC
    assert data_origin(customer_id, "CUST-2001", DEMO_OIDC_ISSUER) == DataOrigin.SYNTHETIC


def test_customer_with_another_reference_s_synthetic_id_is_not_synthetic() -> None:
    customer_id = synthetic_customer_id("CUST-2001")

    assert data_origin(customer_id, "CUST-2002", OTHER_ISSUER) == DataOrigin.UNKNOWN


def test_demo_engineer_s_data_about_another_customer_is_demo() -> None:
    assert data_origin(uuid.uuid4(), "CUST-1001", DEMO_OIDC_ISSUER) == DataOrigin.DEMO


def test_unrecognized_data_is_unknown_not_real() -> None:
    assert data_origin(uuid.uuid4(), "CUST-2001", OTHER_ISSUER) == DataOrigin.UNKNOWN
