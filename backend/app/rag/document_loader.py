
from pathlib import Path
from pypdf import PdfReader

from docx import Document


def load_pdf(file_path: str) -> dict:
    """
    Extract text from a PDF document.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    reader = PdfReader(str(path))

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        extracted_pages.append({
            "page_number": page_number,
            "text": text.strip()
        })

    full_text = "\n\n".join(
        page["text"] for page in extracted_pages
        if page["text"]
    )

    if not full_text.strip():
        raise ValueError(
            "No extractable text found. The PDF may contain scanned images."
        )

    return {
        "filename": path.name,
        "page_count": len(reader.pages),
        "pages": extracted_pages,
        "text": full_text
    }


def load_txt(file_path: str) -> dict:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() != ".txt":
        raise ValueError("Only TXT files are supported.")

    text = path.read_text(encoding="utf-8")

    if not text.strip():
        raise ValueError("The TXT file is empty.")

    return {
        "filename": path.name,
        "text": text.strip()
    }


def load_docx(file_path: str) -> dict:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() != ".docx":
        raise ValueError("Only DOCX files are supported.")

    document = Document(str(path))

    paragraphs = [
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    full_text = "\n\n".join(paragraphs)

    if not full_text:
        raise ValueError("No extractable text found in DOCX.")

    return {
        "filename": path.name,
        "text": full_text
    }

