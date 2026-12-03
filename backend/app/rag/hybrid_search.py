
from backend.app.rag.bm25_search import search_bm25
from backend.app.rag.search import search_documents




def reciprocal_rank_fusion(
    bm25_results: list[dict],
    vector_results: list[dict],
    k: int = 60,
    limit: int = 5
):
    """
    Combine BM25 and vector search rankings using RRF.
    """

    fused_scores = {}
    chunk_lookup = {}

    # Process both search rankings
    for ranking in [bm25_results, vector_results]:

        for rank, chunk in enumerate(ranking, start=1):

            chunk_id = chunk["chunk_id"]

            if chunk_id not in fused_scores:
                fused_scores[chunk_id] = 0.0
                chunk_lookup[chunk_id] = chunk

            fused_scores[chunk_id] += 1 / (k + rank)

    # Sort chunks by their combined RRF scores
    ranked_chunk_ids = sorted(
    fused_scores,
    key=lambda chunk_id: fused_scores[chunk_id],
    reverse=True
)[:limit]

    # Prepare final results
    results = []

    for chunk_id in ranked_chunk_ids:

        result = chunk_lookup[chunk_id].copy()
        result["rrf_score"] = fused_scores[chunk_id]

        results.append(result)

    return results




def hybrid_search(question: str, bm25, all_chunks, limit: int = 5, client=None):

    print(f"\n\n{'=' * 70}")
    print(f"QUESTION: {question}")
    print(f"{'=' * 70}")

    # Step 1: Keyword search
    bm25_results = search_bm25(
        question,
        bm25,
        all_chunks,
        limit=20
    )

    # Step 2: Semantic search
    vector_results = search_documents(
        question,
        limit=20,
        client=client
    )

    # Step 3: Print BM25 results
    print("\n========== BM25 RESULTS ==========")

    for rank, chunk in enumerate(bm25_results, start=1):
        print(f"Rank: {rank}")
        print(f"Page: {chunk['page_number']}")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Text: {chunk['text'][:200]}")
        print("--------------------------------")

    # Step 4: Print vector results
    print("\n========== VECTOR RESULTS ==========")

    for rank, chunk in enumerate(vector_results, start=1):
        print(f"Rank: {rank}")
        print(f"Page: {chunk['page_number']}")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Vector Score: {chunk['score']:.4f}")
        print(f"Text: {chunk['text'][:200]}")
        print("--------------------------------")

    # Step 5: Combine both rankings
    hybrid_results = reciprocal_rank_fusion(
        bm25_results,
        vector_results,
        limit=limit
    )

    print("\nPAGE 67 DEBUG")

    for chunk in bm25_results:
        if chunk["page_number"] == 67:
            print("BM25:", chunk["chunk_id"])

    for chunk in vector_results:
        if chunk["page_number"] == 67:
            print("VECTOR:", chunk["chunk_id"])

    # Step 6: Print final RRF results
    print("\n========== FINAL RRF RESULTS ==========")

    for rank, chunk in enumerate(hybrid_results, start=1):
        print(f"Rank: {rank}")
        print(f"Page: {chunk['page_number']}")
        print(f"RRF Score: {chunk['rrf_score']:.6f}")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print("--------------------------------")

    return hybrid_results



if __name__ == "__main__":

    from backend.app.rag.bm25_indexer import load_bm25_index

    # Load the index once
    bm25, all_chunks = load_bm25_index()

    question = "What are the customer due diligence requirements under FATF?"

    results = hybrid_search(
        question,
        bm25,
        all_chunks,
        limit=5
    )

    for rank, result in enumerate(results, start=1):
        print(f"\n--- Hybrid Result {rank} ---")
        print("RRF Score:", round(result["rrf_score"], 6))
        print("Source:", result["source"])
        print("Page:", result["page_number"])
        print("Chunk ID:", result["chunk_id"])
        print("Text:", result["text"])
