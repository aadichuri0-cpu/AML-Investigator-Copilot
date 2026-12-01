
from backend.app.rag.embeddings import generate_embeddings
from backend.app.rag.vector_store import (
    get_qdrant_client,
    COLLECTION_NAME
)


def search_documents(
    question: str,
    limit: int = 5,
    client=None
):
    """
    Search Qdrant for semantically relevant document chunks.

    If a client is supplied, reuse it.
    Otherwise, create a temporary client for standalone use.
    """

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    query_vector = generate_embeddings([question])[0]

    # Reuse the supplied client, or create one for standalone searches.
    owns_client = client is None

    if owns_client:
        client = get_qdrant_client()

    try:
        search_results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector.tolist(),
            limit=limit,
            with_payload=True
        )

        results = []

        for point in search_results.points:
            payload = point.payload

            results.append({
                "chunk_id": payload["chunk_id"],
                "text": payload["text"],
                "source": payload["source"],
                "page_number": payload["page_number"],
                "score": float(point.score)
            })

        return results

    finally:
        # Only close clients that this function created.
        if owns_client:
            client.close()
