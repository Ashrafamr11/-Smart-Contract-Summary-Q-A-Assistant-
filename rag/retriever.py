from __future__ import annotations

"""
rag/retriever.py
----------------
Handles similarity search against the FAISS vector store.
Retrieves the top-k most relevant chunks for a given query.
"""

from rag.vector_store import load_vector_store

# Number of chunks to retrieve per query
TOP_K = 6


def retrieve_chunks(query: str) -> list[dict]:
    """
    Retrieve the most relevant document chunks for a user query.

    Converts the query to an embedding and performs similarity search
    against the stored FAISS index.

    Args:
        query: The user's question string.

    Returns:
        List of dicts, each containing:
            - "content": the chunk text
            - "metadata": the chunk metadata (includes chunk_index)
    """
    # Load the persisted FAISS index
    vector_store = load_vector_store()

    # Perform similarity search — returns LangChain Document objects
    results = vector_store.similarity_search(query, k=TOP_K)

    # Format results into simple dicts
    retrieved = []
    for doc in results:
        retrieved.append({
            "content": doc.page_content,
            "metadata": doc.metadata
        })

    return retrieved
