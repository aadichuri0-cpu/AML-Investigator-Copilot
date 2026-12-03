
from backend.app.evaluation.retrieval_dataset import EVALUATION_DATASET

from backend.app.rag.bm25_indexer import load_bm25_index
from backend.app.rag.hybrid_search import hybrid_search
from backend.app.rag.vector_store import get_qdrant_client


def calculate_recall_at_k(
    relevant_pages: set[tuple[str, int]],
    retrieved_pages: set[tuple[str, int]]
) -> float:

    if not relevant_pages:
        raise ValueError("Relevant pages cannot be empty.")

    relevant_found = relevant_pages.intersection(retrieved_pages)

    recall = len(relevant_found) / len(relevant_pages)

    return recall


def evaluate_retrieval(k: int = 5):

    # Load resources once
    bm25, all_chunks = load_bm25_index()
    client = get_qdrant_client()

    scores = []

    try:
        for item in EVALUATION_DATASET:

            question = item["question"]

            relevant_pages = set(item["relevant_pages"])

            # Retrieve top-k chunks
            results = hybrid_search(
                question=question,
                bm25=bm25,
                all_chunks=all_chunks,
                limit=k,
                client=client
            )

            # Extract unique (PDF filename, physical page number) pairs
            retrieved_pages = {
                (chunk["source"], chunk["page_number"])
                for chunk in results
            }

            for rank, chunk in enumerate(results, start=1):
                print(f"\nRank: {rank}")
                print(f"Page: {chunk['page_number']}")
                print(f"Source: {chunk['source']}")
                print(f"Text: {chunk['text'][:300]}")

            # Calculate Recall@k
            recall = calculate_recall_at_k(
                relevant_pages,
                retrieved_pages
            )

            scores.append(recall)

            print("\nQuestion:", question)
            print("Expected relevant pages:", relevant_pages)
            print("Retrieved pages:", retrieved_pages)
            print(f"Recall@{k}: {recall:.2%}")

        # Calculate average Recall@k
        average_recall = sum(scores) / len(scores)

        print("\n" + "=" * 50)
        print(f"Average Recall@{k}: {average_recall:.2%}")
        print("=" * 50)

    finally:
        client.close()


if __name__ == "__main__":
    evaluate_retrieval(k=5)
