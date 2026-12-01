
from uuid import uuid5, NAMESPACE_URL

from qdrant_client import models

from backend.app.rag.document_loader import load_pdf
from backend.app.rag.chunker import chunk_document
from backend.app.rag.embeddings import generate_embeddings
from backend.app.rag.vector_store import (
    get_qdrant_client,
    create_collection,
    COLLECTION_NAME
)


DOCUMENT_PATHS = [
    "data/raw/aml_documents/fatf_recommendations.pdf",
    "data/raw/aml_documents/fatf_risk_assessment.pdf",
    "data/raw/aml_documents/fatf_risk_based_banking.pdf"
]


def ingest_documents():
    client = get_qdrant_client()

    try:
        create_collection(client)

        all_chunks = []

        # Step 1: Load and chunk all documents
        for path in DOCUMENT_PATHS:
            print(f"\nProcessing: {path}")

            document = load_pdf(path)
            chunks = chunk_document(document)

            all_chunks.extend(chunks)

            print("Chunks created:", len(chunks))

        print("\nTotal chunks:", len(all_chunks))

        # Step 2: Generate embeddings
        texts = [chunk["text"] for chunk in all_chunks]
        embeddings = generate_embeddings(texts)

        # Step 3: Prepare Qdrant records
        points = []

        for chunk, vector in zip(all_chunks, embeddings):
            point_id = str(
                uuid5(
                    NAMESPACE_URL,
                    f"{chunk['source']}:{chunk['chunk_id']}"
                )
            )

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload={
                        "chunk_id": chunk["chunk_id"],
                        "text": chunk["text"],
                        "source": chunk["source"],
                        "page_number": chunk["page_number"],
                        "strategy": "recursive"
                    }
                )
            )

        # Step 4: Insert records in batches
        batch_size = 64

        for start in range(0, len(points), batch_size):
            batch = points[start:start + batch_size]

            client.upsert(
                collection_name=COLLECTION_NAME,
                points=batch
            )

            print(
                f"Uploaded {min(start + batch_size, len(points))}"
                f"/{len(points)} chunks"
            )

        print("\nIngestion completed successfully!")

        print(
            "Stored points:",
            client.count(
                collection_name=COLLECTION_NAME,
                exact=True
            ).count
        )

    finally:
        client.close()


if __name__ == "__main__":
    ingest_documents()
