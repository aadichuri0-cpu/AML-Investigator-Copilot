from backend.app.rag.document_loader import (
    load_pdf,
    load_txt,
    load_docx
)

# Test PDF
pdf = load_pdf(
    "data/raw/aml_documents/fatf_recommendations.pdf"
)

print("\n--- PDF TEST ---")
print(pdf["filename"])
print("Pages:", pdf["page_count"])
print("Characters:", len(pdf["text"]))


# Test TXT
txt = load_txt(
    "data/raw/aml_documents/sample.txt"
)

print("\n--- TXT TEST ---")
print(txt["filename"])
print(txt["text"])


# Test DOCX
docx = load_docx(
    "data/raw/aml_documents/sample.docx"
)

print("\n--- DOCX TEST ---")
print(docx["filename"])
print(docx["text"])