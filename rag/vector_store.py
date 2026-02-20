from __future__ import annotations

"""
rag/vector_store.py
-------------------
Manages the FAISS vector store: creation, saving, and loading.
Stores document chunk embeddings for similarity search.
"""

import os
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rag.singletons import RAGSingletons

# Directory where the FAISS index is persisted on disk
INDEX_DIR = "faiss_index"


def create_vector_store(chunks: list[dict]) -> FAISS:
    """
    Create a FAISS vector store from a list of text chunks.

    Each chunk dict must have:
        - "content": the text string
        - "metadata": dict with at least "chunk_index"

    The index is automatically saved to disk after creation.

    Args:
        chunks: List of chunk dicts from the chunking module.

    Returns:
        A FAISS vector store instance.
    """
    # Convert chunk dicts into LangChain Document objects
    documents = [
        Document(
            page_content=chunk["content"],
            metadata=chunk["metadata"]
        )
        for chunk in chunks
    ]

    # Get the singleton embedding model
    embeddings = RAGSingletons.get_embeddings()

    # Create FAISS index from documents
    vector_store = FAISS.from_documents(documents, embeddings)

    # Save the index to disk for reuse
    save_vector_store(vector_store)

    # Set as the current loaded index in singletons
    RAGSingletons.set_vector_store(vector_store)

    return vector_store


def save_vector_store(vector_store: FAISS) -> None:
    """
    Save the FAISS vector store to the local disk.

    Args:
        vector_store: The FAISS instance to persist.
    """
    vector_store.save_local(INDEX_DIR)


def load_vector_store() -> FAISS:
    """
    Load an existing FAISS vector store from disk.

    Returns:
        A FAISS vector store instance.

    Raises:
        FileNotFoundError: If no saved index exists.
    """
    vector_store = RAGSingletons.get_vector_store()
    
    if vector_store is None:
        raise FileNotFoundError(
            f"No FAISS index found at '{INDEX_DIR}'. "
            "Please upload a document first."
        )

    return vector_store
