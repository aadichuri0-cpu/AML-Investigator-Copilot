
from backend.app.rag.bm25_indexer import (
    load_bm25_index,
    tokenize
)


def search_bm25(question: str, bm25, all_chunks, limit: int = 5):
    """Retrieve relevant chunks using the loaded BM25 index."""

    query_tokens = tokenize(question)
    scores = bm25.get_scores(query_tokens)

    ranked_indices = scores.argsort()[::-1][:limit]

    results = []

    for index in ranked_indices:
        chunk = all_chunks[index]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "source": chunk["source"],
            "page_number": chunk["page_number"],
            "score": float(scores[index])
        })

    return results


if __name__ == "__main__":

    bm25, all_chunks = load_bm25_index()

    question = "What are the customer due diligence requirements under FATF?"

    results = search_bm25(question, bm25, all_chunks)

    for rank, result in enumerate(results, start=1):
        print(f"\n--- BM25 Result {rank} ---")
        print("Source:", result["source"])
        print("Page:", result["page_number"])
        print("Score:", round(result["score"], 4))
        print("Text:", result["text"])
