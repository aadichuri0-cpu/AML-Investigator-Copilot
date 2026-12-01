
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_document(document: dict) -> list[dict]:
    """
    Split an extracted document into smaller chunks
    while preserving source and page metadata.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1800,
        chunk_overlap=250,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []

    for page in document["pages"]:
        page_text = page["text"]

        if not page_text.strip():
            continue

        page_chunks = splitter.split_text(page_text)

        for chunk_index, chunk_text in enumerate(page_chunks):
            chunks.append({
                "chunk_id": f"{document['filename']}_page_{page['page_number']}_chunk_{chunk_index}",
                "text": chunk_text,
                "source": document["filename"],
                "page_number": page["page_number"]
            })

    if not chunks:
        raise ValueError("No chunks were generated from this document.")

    return chunks
