
import asyncio

from backend.app.rag.bm25_indexer import load_bm25_index
from backend.app.rag.hybrid_search import hybrid_search
from backend.app.rag.generator import generate_answer


async def main():

    # 1. Load the BM25 index
    bm25, all_chunks = load_bm25_index()

    # 2. Ask an investigator's question
    question = "What are the customer due diligence requirements under FATF?"

    # 3. Retrieve relevant document chunks
    retrieved_chunks = hybrid_search(
        question,
        bm25,
        all_chunks,
        limit=5
    )

    print("\nRetrieved", len(retrieved_chunks), "chunks.")

    # 4. Generate an answer using Gemini
    result = await generate_answer(
        question,
        retrieved_chunks
    )

    # 5. Display the answer
    print("\n========== GEMINI ANSWER ==========\n")
    print(result["answer"])

    # 6. Display source references
    print("\n========== SOURCES ==========\n")

    for source in result["sources"]:
        print(
            f"[SOURCE {source['source_id']}] "
            f"{source['source']} | "
            f"Page {source['page_number']}"
        )


if __name__ == "__main__":
    asyncio.run(main())
