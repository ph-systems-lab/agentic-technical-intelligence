"""Recognition of known demo and synthetic data.

The local seed scripts create records whose identity is fixed: the synthetic
dataset's customers have IDs derived from ``SYNTHETIC_SEED_ID_NAMESPACE``, and
the demo engineers sign in through the local Keycloak demo realm,
``DEMO_OIDC_ISSUER``. The scripts import these values from here, so the
application recognizes exactly the records they create.

Recognition is conservative. Data is ``synthetic`` or ``demo`` only when that
identity proves it; everything else is ``unknown``, never assumed real. The
deployment environment, ``APP_ENVIRONMENT``, says where the application runs,
not what data it holds, so it is not used.
"""

import uuid
from enum import StrEnum

# Derives the fixed IDs of the synthetic dataset's records; see ``scripts/seed_synthetic.py``.
SYNTHETIC_SEED_ID_NAMESPACE = uuid.UUID("363fc29d-fcc0-45fd-9bd3-a4eddc3dcecc")

# The issuer of the local Keycloak demo realm in compose.yaml.
DEMO_OIDC_ISSUER = "http://localhost:8080/realms/ati-demo"


class DataOrigin(StrEnum):
    """Where data is known to come from."""

    # Concerns a customer of the synthetic dataset.
    SYNTHETIC = "synthetic"
    # Recorded by a demo engineer of the local demo realm.
    DEMO = "demo"
    # Not recognized as demo or synthetic; possibly, but not necessarily, real usage.
    UNKNOWN = "unknown"


def synthetic_customer_id(reference: str) -> uuid.UUID:
    """Return the fixed ID of the synthetic dataset's customer with this reference."""
    return uuid.uuid5(SYNTHETIC_SEED_ID_NAMESPACE, f"customer:{reference}")


def data_origin(
    customer_id: uuid.UUID, customer_reference: str, engineer_issuer: str
) -> DataOrigin:
    """Classify data about a customer recorded by an engineer.

    Args:
        customer_id: The customer's verified internal ID.
        customer_reference: The customer's stored reference.
        engineer_issuer: The OIDC issuer of the engineer who recorded the data.

    Returns:
        ``synthetic`` if the customer is one of the synthetic dataset's;
        otherwise ``demo`` if the engineer signed in through the demo realm;
        otherwise ``unknown``.
    """
    if customer_id == synthetic_customer_id(customer_reference):
        return DataOrigin.SYNTHETIC
    if engineer_issuer == DEMO_OIDC_ISSUER:
        return DataOrigin.DEMO
    return DataOrigin.UNKNOWN
