
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

class TransactionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    timestamp: str

    from_bank: str
    from_country: str
    to_bank: str
    to_country: str

    receiving_currency: str
    payment_currency: str
    payment_format: str

    amount_received: float
    amount_paid: float

class BatchTransactionRequest(BaseModel):

    transactions: list[TransactionRequest]


class RagQuestionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=3,
        description="The AML-related question asked by the user."
    )

    limit: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of relevant document chunks to retrieve."
    )


class InvestigationReviewRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    review_status: Literal[
        "Pending",
        "Approved",
        "Escalated"
    ]

    review_notes: str | None = Field(
        default=None,
        max_length=5000,
        description="Investigator's review notes."
    )
