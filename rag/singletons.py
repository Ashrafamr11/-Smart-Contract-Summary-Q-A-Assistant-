"""
rag/singletons.py
-----------------
Implements Singleton pattern for embedding model, vector store, and LLM.
Ensures models load only ONCE at application startup, significantly
reducing latency across multiple requests.
"""

import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import FAISS

class RAGSingletons:
    _embeddings = None
    _llm = None
    _vector_store = None

    @classmethod
    def get_embeddings(cls):
        if cls._embeddings is None:
            # If HF_TOKEN is available, authenticate automatically
            token = os.environ.get("HF_TOKEN")
            if token:
                from huggingface_hub import login
                login(token=token)
            
            # Load the embedding model ONCE
            cls._embeddings = HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True}
            )
        return cls._embeddings

    @classmethod
    def get_llm(cls):
        if cls._llm is None:
            # Load the LLM client ONCE
            cls._llm = OllamaLLM(
                model="mistral",
                temperature=0,
                num_gpu=0  # Force CPU to avoid CUDA errors
            )
        return cls._llm

    @classmethod
    def get_vector_store(cls):
        if cls._vector_store is None:
            index_dir = "faiss_index"
            if os.path.exists(index_dir):
                # Load existing index on startup if available
                cls._vector_store = FAISS.load_local(
                    index_dir,
                    cls.get_embeddings(),
                    allow_dangerous_deserialization=True
                )
        return cls._vector_store

    @classmethod
    def set_vector_store(cls, vs: FAISS):
        cls._vector_store = vs

    @classmethod
    def load_all_models(cls):
        """Force pre-load all models into memory to avoid startup latency later."""
        cls.get_embeddings()
        cls.get_llm()
        cls.get_vector_store()
