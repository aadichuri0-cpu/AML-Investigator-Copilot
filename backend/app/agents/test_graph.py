import asyncio

from backend.app.agents.graph import build_graph
from backend.app.rag.bm25_indexer import load_bm25_index
from backend.app.rag.vector_store import get_qdrant_client


async def main():

    # Step 1: Load shared RAG resources
    bm25, all_chunks = load_bm25_index()
    qdrant_client = get_qdrant_client()

    try:
        # Step 2: Build the graph
        graph = build_graph()

        # Step 3: Prepare runtime context
        context = {
            "bm25": bm25,
            "all_chunks": all_chunks,
            "qdrant_client": qdrant_client
        }

        # Step 4: Prepare initial investigation state
        initial_state = {
            "transaction_id": "TXN-1001",

            "transaction_data": {
                "timestamp": "2022-09-01 00:21:00",
                "from_bank": "Saudi Arabia Bank #4",
                "from_country": "US",
                "to_bank": "Saudi Arabia Bank #4",
                "to_country": "US",
                "receiving_currency": "SAR",
                "payment_currency": "SAR",
                "payment_format": "Reinvestment",
                "amount_received": 4945.89,
                "amount_paid": 4945.89,
            },

            "risk_score": None,
            "risk_prediction": None,
            "risk_threshold": None,
            "retrieved_documents": [],
            "investigation_summary": None,
            "investigation_report": None
        }

        # Step 5: Execute the graph
        result = await graph.ainvoke(
            initial_state,
            context=context
        )

        # Step 6: Display results
        print("\nAML INVESTIGATION RESULTS")
        print("=" * 50)

        print("Transaction ID:", result["transaction_id"])
        print("Risk Score:", result["risk_score"])
        print("Risk Prediction:", result["risk_prediction"])

        print("\nINVESTIGATION SUMMARY:")
        print(result["investigation_summary"])

        print("\nSTRUCTURED INVESTIGATION REPORT:")
        print("=" * 50)

        for key, value in result["investigation_report"].items():
            print(f"\n{key.upper()}:")
            print(value)

    finally:
        qdrant_client.close()


if __name__ == "__main__":
    asyncio.run(main())