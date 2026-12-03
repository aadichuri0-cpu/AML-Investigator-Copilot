
from backend.app.rag.embeddings import generate_embeddings
from backend.app.rag.vector_store import COLLECTION_NAME, get_qdrant_client


def search_documents(
    question: str,
    limit: int = 5,
    client=None
):
    """
    Search Qdrant for semantically relevant document chunks.
    Reuse an existing client when one is supplied.
    """

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    # Convert the investigator's question into an embedding.
    query_vector = generate_embeddings([question])[0]

    # Check whether we received an existing Qdrant client.
    owns_client = client is None

    # Create a client only if nobody supplied one.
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
        # Close only clients created inside this function.
        if owns_client:
            client.close()
