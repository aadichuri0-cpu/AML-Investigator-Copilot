
from qdrant_client import QdrantClient, models
from uuid import uuid5, NAMESPACE_URL

COLLECTION_NAME = "aml_documents_recursive"
VECTOR_SIZE = 1024


def get_qdrant_client():
    """
    Connect to a locally persisted Qdrant database.
    """
    return QdrantClient(path="data/qdrant")


def create_collection(client):
    """
    Create our collection if it does not already exist.
    """
    if client.collection_exists(COLLECTION_NAME):
        print(f"Collection '{COLLECTION_NAME}' already exists.")
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE
        )
    )

    print(f"Collection '{COLLECTION_NAME}' created.")
