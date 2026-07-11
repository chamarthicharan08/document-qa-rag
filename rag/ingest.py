"""
ingest.py
Loads documents (PDF or TXT) from a folder, splits them into overlapping
chunks, and returns a list of chunk dicts ready for embedding.
"""

import os
from pypdf import PdfReader


def load_text_from_pdf(filepath: str) -> str:
    """Extract raw text from a PDF file."""
    reader = PdfReader(filepath)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text() or ""
        text += page_text + "\n"
    return text


def load_text_from_txt(filepath: str) -> str:
    """Read raw text from a .txt or .md file."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """
    Split text into overlapping chunks by character count.
    Overlap keeps context from being cut off at chunk boundaries.
    """
    text = " ".join(text.split())  # normalize whitespace
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def load_and_chunk_documents(folder_path: str) -> list[dict]:
    """
    Walk a folder of .pdf / .txt / .md files, extract text, and chunk it.
    Returns a list of {"text": ..., "source": ..., "chunk_id": ...}.
    """
    all_chunks = []

    for filename in sorted(os.listdir(folder_path)):
        filepath = os.path.join(folder_path, filename)
        ext = filename.lower().split(".")[-1]

        if ext == "pdf":
            text = load_text_from_pdf(filepath)
        elif ext in ("txt", "md"):
            text = load_text_from_txt(filepath)
        else:
            continue  # skip unsupported file types

        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "source": filename,
                "chunk_id": f"{filename}::chunk_{i}",
            })

    return all_chunks
