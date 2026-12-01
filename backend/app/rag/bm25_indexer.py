
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from backend.app.rag.document_loader import load_pdf
from backend.app.rag.chunker import chunk_document


INDEX_PATH = Path("data/processed/bm25/bm25_store.pkl")

DOCUMENT_PATHS = [
    "data/raw/aml_documents/fatf_recommendations.pdf",
    "data/raw/aml_documents/fatf_risk_assessment.pdf",
    "data/raw/aml_documents/fatf_risk_based_banking.pdf"
]


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase individual words."""
    return re.findall(r"\b\w+\b", text.lower())


def build_bm25_index():
    """Build a BM25 index from all document chunks."""

    all_chunks = []

    for path in DOCUMENT_PATHS:
        print(f"Loading: {path}")

        document = load_pdf(path)
        chunks = chunk_document(document)
        all_chunks.extend(chunks)

    tokenized_corpus = [
        tokenize(chunk["text"])
        for chunk in all_chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    print("\nBM25 index created.")
    print("Total chunks indexed:", len(all_chunks))

    return bm25, all_chunks


def save_bm25_index(bm25, chunks):
    """Save the BM25 index and its corresponding chunks."""

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "bm25": bm25,
        "chunks": chunks
    }

    with open(INDEX_PATH, "wb") as file:
        pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)

    print("BM25 index saved successfully!")
    print("Location:", INDEX_PATH)


def load_bm25_index():
    """Load the previously saved BM25 index and chunks."""

    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            "BM25 index not found. Run bm25_indexer first."
        )

    with open(INDEX_PATH, "rb") as file:
        data = pickle.load(file)

    print("BM25 index loaded successfully!")

    return data["bm25"], data["chunks"]


def build_and_save():
    """Build the index once and save it for future searches."""

    print("Building BM25 index...")

    bm25, chunks = build_bm25_index()

    save_bm25_index(bm25, chunks)


if __name__ == "__main__":
    build_and_save()
