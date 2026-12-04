from typing import TypedDict, Any


class InvestigationContext(TypedDict):

    bm25: Any

    all_chunks: list[dict]

    qdrant_client: Any