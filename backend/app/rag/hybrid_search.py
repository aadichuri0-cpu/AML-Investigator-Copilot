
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



def hybrid_search(question: str,bm25,all_chunks, limit: int = 5):
    """
    Retrieve documents using BM25 and vector search,
    then combine their rankings using RRF.
    """

    # Step 2: Run keyword search
    bm25_results = search_bm25(
        question,
        bm25,
        all_chunks,
        limit=limit
    )

    # Step 3: Run semantic vector search
    vector_results = search_documents(
        question,
        limit=limit
    )

    # Step 4: Combine both rankings
    hybrid_results = reciprocal_rank_fusion(
        bm25_results,
        vector_results,
        limit=limit
    )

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
