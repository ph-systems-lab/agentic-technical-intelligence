"""Engineer identity and session persistence models."""

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import DateTime, Enum, ForeignKey, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.database import Base

# Length of a hex-encoded SHA-256 digest.
TOKEN_HASH_LENGTH = 64


class Role(StrEnum):
    """A role granted to an engineer."""

    SUPPORT_ENGINEER = "support_engineer"
    ADMIN = "admin"
    # Runs Demo Mode demonstrations where Demo Mode is enabled; grants no customer access.
    DEMO_OPERATOR = "demo_operator"


class Engineer(Base):
    """An engineer, identified by their subject at an OIDC provider.

    Engineers are matched by issuer and subject only. Email and display name are
    informational and refreshed from the provider at each login.
    """

    __tablename__ = "engineers"
    __table_args__ = (
        UniqueConstraint("oidc_issuer", "oidc_subject", name="uq_engineers_oidc_identity"),
        {"schema": "identity"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    oidc_issuer: Mapped[str] = mapped_column(Text)
    oidc_subject: Mapped[str] = mapped_column(Text)
    email: Mapped[str | None] = mapped_column(Text)
    display_name: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_login_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class EngineerSession(Base):
    """A server-side browser session of an authenticated engineer.

    Only a hash of the session token is stored, so database contents cannot be
    used as session cookies.
    """

    __tablename__ = "sessions"
    __table_args__ = {"schema": "identity"}

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    token_hash: Mapped[str] = mapped_column(String(TOKEN_HASH_LENGTH), unique=True)
    engineer_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("identity.engineers.id", ondelete="CASCADE"), index=True
    )
    csrf_token: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class LoginRequest(Base):
    """An OIDC login in progress, from the redirect to the provider until the callback.

    Keyed by a hash of the OAuth ``state`` value. Each login request can be
    completed at most once.
    """

    __tablename__ = "login_requests"
    __table_args__ = {"schema": "identity"}

    state_hash: Mapped[str] = mapped_column(String(TOKEN_HASH_LENGTH), primary_key=True)
    nonce: Mapped[str] = mapped_column(Text)
    code_verifier: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class EngineerRole(Base):
    """A role granted to an engineer. An engineer can hold several roles, or none."""

    __tablename__ = "engineer_roles"
    __table_args__ = {"schema": "identity"}

    engineer_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("identity.engineers.id", ondelete="CASCADE"), primary_key=True
    )
    role: Mapped[Role] = mapped_column(
        Enum(
            Role,
            name="role",
            native_enum=False,
            create_constraint=True,
            length=32,
            values_callable=lambda roles: [role.value for role in roles],
        ),
        primary_key=True,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class CustomerAccessAssignment(Base):
    """An explicit grant of access to one customer for one engineer.

    Engineers can access only customers assigned to them; no assignment means no access.
    """

    __tablename__ = "customer_access_assignments"
    __table_args__ = {"schema": "identity"}

    engineer_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("identity.engineers.id", ondelete="CASCADE"), primary_key=True
    )
    customer_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey(Customer.id, ondelete="CASCADE"), primary_key=True, index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
