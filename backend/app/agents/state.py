from typing import TypedDict, Optional

class InvestigationState(TypedDict):
    transaction_id: str
    transaction_data: dict

    risk_score: Optional[float]
    risk_prediction: Optional[str]
    risk_threshold: Optional[float]

    retrieved_documents: list[dict]

    investigation_report: Optional[dict]
    investigation_summary: Optional[str]
    