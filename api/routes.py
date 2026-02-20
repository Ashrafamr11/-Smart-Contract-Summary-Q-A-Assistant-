from __future__ import annotations

"""
api/routes.py
-------------
FastAPI application with endpoints for file upload, Q&A, and summarization.
Integrates the ingestion and RAG pipeline modules.
"""

import os
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from ingestion.loader import load_document
from rag.chunking import chunk_text
from rag.vector_store import create_vector_store
from rag.qa_chain import ask_question, summarize_document, clear_history

# --- FastAPI App ---
app = FastAPI(
    title="Smart Contract Q&A Assistant",
    description="Upload a contract and ask questions about it using RAG.",
    version="1.0.0"
)


# --- Request/Response Models ---
class QuestionRequest(BaseModel):
    """Request body for the /ask endpoint."""
    question: str


class AnswerResponse(BaseModel):
    """Response body for the /ask endpoint."""
    answer: str
    sources: list[dict]


class SummaryResponse(BaseModel):
    """Response body for the /summary endpoint."""
    summary: str


class UploadResponse(BaseModel):
    """Response body for the /upload endpoint."""
    message: str
    num_chunks: int


# --- Endpoints ---

@app.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """
    Upload a PDF or DOCX contract file.

    Processing pipeline:
        1. Save uploaded file to a temporary location.
        2. Extract text using the ingestion module.
        3. Split text into chunks.
        4. Create FAISS vector store from chunks.
        5. Clear any previous conversation history.

    Returns:
        Success message with the number of chunks created.
    """
    # Validate file extension
    filename = file.filename or ""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in (".pdf", ".docx"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Please upload a PDF or DOCX file."
        )

    # Save the uploaded file to a temp location
    try:
        suffix = ext
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")

    # Run the ingestion pipeline
    try:
        # Step 1: Extract text
        text = load_document(tmp_path)

        # Step 2: Chunk the text
        chunks = chunk_text(text)

        # Step 3: Create vector store (also saves to disk)
        create_vector_store(chunks)

        # Step 4: Clear previous conversation history for the new document
        clear_history()

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {e}")
    finally:
        # Clean up temp file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return UploadResponse(
        message=f"File '{filename}' processed successfully.",
        num_chunks=len(chunks)
    )


@app.post("/ask", response_model=AnswerResponse)
async def ask(request: QuestionRequest):
    """
    Ask a question about the uploaded contract.

    Uses the RAG pipeline:
        1. Retrieve relevant chunks from FAISS.
        2. Send chunks + question to the LLM.
        3. Return the answer with source citations.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = ask_question(request.question)
        return AnswerResponse(
            answer=result["answer"],
            sources=result["sources"]
        )
    except FileNotFoundError:
        raise HTTPException(
            status_code=400,
            detail="No document uploaded yet. Please upload a contract first."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"QA failed: {e}")


@app.get("/summary", response_model=SummaryResponse)
async def summary():
    """
    Generate a summary of the uploaded contract.

    Retrieves representative chunks and asks the LLM
    to produce a concise summary.
    """
    try:
        result = summarize_document()
        return SummaryResponse(summary=result)
    except FileNotFoundError:
        raise HTTPException(
            status_code=400,
            detail="No document uploaded yet. Please upload a contract first."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Summarization failed: {e}")
