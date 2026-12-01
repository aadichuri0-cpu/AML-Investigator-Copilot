
from backend.app.rag.document_loader import load_pdf
from backend.app.rag.chunker import chunk_document
from backend.app.rag.embeddings import generate_embeddings


document = load_pdf(
    "data/raw/aml_documents/fatf_recommendations.pdf"
)

chunks = chunk_document(document)

texts = [chunk["text"] for chunk in chunks]

embeddings = generate_embeddings(texts)

print("\n--- EMBEDDING RESULTS ---")
print("Number of chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
print("Vector dimensions:", embeddings.shape[1])
print("First vector:", embeddings[0][:10])

print(
    "First vector norm:",
    round(float((embeddings[0] ** 2).sum() ** 0.5), 4)
)
