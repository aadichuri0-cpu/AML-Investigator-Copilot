
from pydantic import BaseModel, ConfigDict


class TransactionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    from_bank: str
    from_country: str
    to_bank: str
    to_country: str

    receiving_currency: str
    payment_currency: str
    payment_format: str

    amount_received: float
    amount_paid: float
    transaction_day: float

    is_cross_border: bool


class BatchTransactionRequest(BaseModel):

    transactions: list[TransactionRequest]
