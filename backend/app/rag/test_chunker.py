
from backend.app.rag.document_loader import load_pdf
from backend.app.rag.chunker import chunk_document

document = load_pdf(
    "data/raw/aml_documents/fatf_recommendations.pdf"
)

chunks = chunk_document(document)

print("Total chunks:", len(chunks))

print("\nFirst chunk:")
print(chunks[0]["text"])

print("\nFirst chunk metadata:")
print({
    "chunk_id": chunks[0]["chunk_id"],
    "source": chunks[0]["source"],
    "page_number": chunks[0]["page_number"]
})

print("\nLargest chunk size:", max(len(c["text"]) for c in chunks))
print("Smallest chunk size:", min(len(c["text"]) for c in chunks))

chunk_sizes = [len(chunk["text"]) for chunk in chunks]

average_size = sum(chunk_sizes) / len(chunk_sizes)

short_chunks = [
    chunk for chunk in chunks
    if len(chunk["text"]) < 200
]

print("\nAverage chunk size:", round(average_size, 2))
print("Chunks below 200 characters:", len(short_chunks))

print("\nFirst 5 short chunks:")

for chunk in short_chunks[:5]:
    print({
        "page": chunk["page_number"],
        "size": len(chunk["text"]),
        "text": chunk["text"][:100]
    })

