import asyncio

from backend.app.rag.bm25_indexer import load_bm25_index
from backend.app.rag.vector_store import get_qdrant_client
from backend.app.rag.hybrid_search import hybrid_search

from backend.app.rag.generator import generate_investigation_report


async def main():

    # 1. Load RAG resources
    bm25, all_chunks = load_bm25_index()
    qdrant_client = get_qdrant_client()

    try:
        # 2. Prepare sample transaction
        transaction = {
            "timestamp": "2022-09-01 00:21:00",
            "from_bank": "Saudi Arabia Bank #4",
            "from_country": "US",
            "to_bank": "Saudi Arabia Bank #4",
            "to_country": "US",
            "receiving_currency": "SAR",
            "payment_currency": "SAR",
            "payment_format": "Reinvestment",
            "amount_received": 4945.89,
            "amount_paid": 4945.89
        }

        # 3. Retrieve regulatory documents
        question = (
            "What FATF guidance addresses customer due diligence, "
            "ongoing monitoring and suspicious transaction reporting?"
        )

        retrieved_chunks = hybrid_search(
            question=question,
            bm25=bm25,
            all_chunks=all_chunks,
            limit=5,
            client=qdrant_client
        )

        # 4. Prepare ML assessment
        risk_assessment = {
            "risk_score": 0.0003,
            "prediction": "not_suspicious",
            "threshold": 0.4
        }

        # 5. Generate investigation report
        report = await generate_investigation_report(
            transaction_id="TXN-1001",
            transaction_data=transaction,
            risk_assessment=risk_assessment,
            retrieved_chunks=retrieved_chunks
        )

        # 6. Display report
        print("\nINVESTIGATION REPORT")
        print("=" * 60)

        for key, value in report.items():
            print(f"\n{key.upper()}:")
            print(value)

    finally:
        qdrant_client.close()


if __name__ == "__main__":
    asyncio.run(main())