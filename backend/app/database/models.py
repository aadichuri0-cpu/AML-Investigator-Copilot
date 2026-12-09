
from sqlalchemy import (
    Column,
    String,
    Float,
    Text,
    DateTime
)

from datetime import datetime, timezone

from backend.app.database.connection import Base


class Investigation(Base):

    __tablename__ = "investigations"

    transaction_id = Column(
        String(20),
        primary_key=True,
        index=True
    )

    transaction_data = Column(
        Text,
        nullable=False
    )

    risk_score = Column(
        Float,
        nullable=False
    )

    risk_prediction = Column(
        String(50),
        nullable=False
    )

    risk_threshold = Column(
        Float,
        nullable=True
    )

    investigation_summary = Column(
        Text,
        nullable=True
    )

    investigation_report = Column(
        Text,
        nullable=True
    )

    retrieved_documents = Column(
        Text,
        nullable=True
    )

    review_status = Column(
        String(30),
        default="Pending",
        nullable=False
    )

    review_notes = Column(
        Text,
        nullable=True
    )

    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )
