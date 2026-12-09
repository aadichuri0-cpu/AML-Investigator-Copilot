
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.rag.bm25_indexer import load_bm25_index
from backend.app.rag.embeddings import load_embedding_model
from backend.app.rag.vector_store import get_qdrant_client
from backend.app.agents.graph import build_graph

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Starting AML Investigator Copilot...")

    # 1. Load BM25 index and document chunks
    bm25, all_chunks = load_bm25_index()

    app.state.bm25 = bm25
    app.state.all_chunks = all_chunks

    print("BM25 index loaded.")

    # 2. Load embedding model
    embedding_model = load_embedding_model()

    app.state.embedding_model = embedding_model

    print("BGE-M3 model loaded.")

    # 3. Create one shared Qdrant client
    qdrant_client = get_qdrant_client()

    app.state.qdrant_client = qdrant_client

    print("Qdrant client initialized.")

    # 4. Build the LangGraph workflow
    graph = build_graph()

    app.state.investigation_graph = graph

    print("LangGraph investigation workflow initialized.")

    try:
        yield

    finally:
        # Close Qdrant when FastAPI shuts down
        qdrant_client.close()

        print("Qdrant client closed.")
        print("AML Investigator Copilot stopped.")
