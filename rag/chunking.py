from __future__ import annotations

"""
rag/chunking.py
---------------
Splits extracted document text into smaller chunks for embedding.
Uses LangChain's RecursiveCharacterTextSplitter.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

# Configuration constants
CHUNK_SIZE = 900      # Maximum characters per chunk
CHUNK_OVERLAP = 150   # Overlap between consecutive chunks


def chunk_text(text: str) -> list[dict]:
    """
    Split the input text into overlapping chunks.

    Each chunk is returned as a dictionary with:
        - "content": the chunk text
        - "metadata": dict containing "chunk_index" (0-based)

    Args:
        text: The full document text to split.

    Returns:
        List of dicts, each with "content" and "metadata" keys.
    """
    # Initialize the text splitter with specified parameters
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,  # Character-based splitting
        separators=["\n\n", "\n", ". ", " ", ""]  # Try to split at natural boundaries
    )

    # Split text into raw chunks
    raw_chunks = splitter.split_text(text)

    # Attach metadata (chunk index) to each chunk
    chunks = []
    for i, chunk in enumerate(raw_chunks):
        chunks.append({
            "content": chunk,
            "metadata": {"chunk_index": i}
        })

    return chunks
