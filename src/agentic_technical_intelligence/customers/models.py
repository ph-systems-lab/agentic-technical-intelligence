"""Customer account persistence models."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from agentic_technical_intelligence.database import Base

CUSTOMER_REFERENCE_MAX_LENGTH = 100


class Customer(Base):
    """A customer account that engineers can investigate.

    ``id`` is the verified internal identifier used for authorization. ``reference``
    is the customer's unique, human-readable account reference, such as ``CUST-1001``.
    """

    __tablename__ = "customers"
    __table_args__ = {"schema": "customers"}

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    reference: Mapped[str] = mapped_column(String(CUSTOMER_REFERENCE_MAX_LENGTH), unique=True)
    name: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
