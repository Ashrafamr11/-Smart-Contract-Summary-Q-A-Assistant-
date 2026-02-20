# Smart Contract Summary & Q&A Assistant

A minimal academic workshop project that demonstrates a **Retrieval Augmented Generation (RAG)** pipeline. Upload a contract (PDF or DOCX) and ask questions about it through a chat interface. The assistant answers using retrieved document chunks and provides source citations.

---

## System Flow

```
┌──────────┐    ┌───────────┐    ┌──────────┐    ┌───────┐    ┌─────────┐
│  Upload  │───▶│ Ingestion │───▶│ Chunking │───▶│ Embed │───▶│  FAISS  │
│  (File)  │    │ (loader)  │    │ (split)  │    │       │    │ (store) │
└──────────┘    └───────────┘    └──────────┘    └───────┘    └────┬────┘
                                                                   │
┌──────────┐    ┌───────────┐    ┌──────────┐    ┌───────┐         │
│  Answer  │◀───│    LLM    │◀───│ Context  │◀───│ Top-K │◀────────┘
│ + Sources│    │ (Mistral) │    │ + Prompt │    │ Search│
└──────────┘    └───────────┘    └──────────┘    └───────┘
                                       ▲
                                       │
                                 ┌───────────┐
                                 │  Question  │
                                 │  (User)    │
                                 └───────────┘
```

## RAG Pipeline Steps

1. **Ingestion** — Extract raw text from uploaded PDF (PyMuPDF/pdfplumber) or DOCX (python-docx).
2. **Chunking** — Split text into 500-character chunks with 100-character overlap using LangChain's `RecursiveCharacterTextSplitter`.
3. **Embedding** — Convert each chunk to a 384-dim vector using `sentence-transformers/all-MiniLM-L6-v2` (runs locally).
4. **Indexing** — Store vectors in a local FAISS index (saved to disk as `faiss_index/`).
5. **Retrieval** — For each user question, embed it and find the top 4 most similar chunks.
6. **Generation** — Send the retrieved chunks + question + conversation history to **Mistral** (via Ollama), which produces a grounded answer with chunk citations.

## Safety & Grounding Guardrails

- The LLM prompt strictly instructs the model to answer **only** from provided context chunks.
- If the answer is not found, the model responds: *"The information is not present in the document."*
- All answers include source chunk citations for traceability.

## Project Structure

```
project/
├── app.py                  # Main entry point (launches API + UI)
├── evaluation.py           # Evaluation/testing pipeline
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── ingestion/
│   └── loader.py           # PDF/DOCX text extraction
├── rag/
│   ├── chunking.py         # Text splitter
│   ├── embedder.py         # Sentence-transformers embeddings
│   ├── vector_store.py     # FAISS index management
│   ├── retriever.py        # Similarity search
│   └── qa_chain.py         # LLM Q&A + summarization
├── api/
│   └── routes.py           # FastAPI endpoints
└── ui/
    └── gradio_app.py       # Gradio web interface
```

## How to Run Locally

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/download/windows) installed and running
- Mistral model pulled: `ollama pull mistral`

### Setup

```bash
# 1. Navigate to the project directory
cd project/

# 2. Create a virtual environment
py -3.10 -m venv venv

# 3. Activate it
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. (Optional) Force CPU mode if you encounter CUDA errors
# Windows PowerShell:
$env:OLLAMA_NUM_GPU="0"
# CMD:
set OLLAMA_NUM_GPU=0

# 6. Run the application
python app.py
```

### Access

- **Gradio UI**: http://localhost:7860
- **FastAPI Docs**: http://localhost:8000/docs

### Usage

1. Open the Gradio UI in your browser.
2. Go to the **Upload** tab and upload a PDF or DOCX contract.
3. Switch to the **Chat** tab and ask questions about the contract.
4. Click **Generate Summary** for a concise contract summary.

### Running Evaluation

After uploading a document, run the evaluation pipeline:

```bash
python evaluation.py
```

This will test retrieval hit rate, QA citation rate, response latency, and summarization, then print a report with metrics and known limitations.

## API Endpoints

| Method | Endpoint   | Description                          |
|--------|-----------|--------------------------------------|
| POST   | `/upload` | Upload a PDF/DOCX file for processing |
| POST   | `/ask`    | Ask a question about the contract     |
| GET    | `/summary`| Get a summary of the contract         |

## Design Decisions

- **PyMuPDF + pdfplumber**: PyMuPDF is fast for standard PDFs; pdfplumber handles complex layouts as a fallback.
- **Character-based chunking**: 500 chars with 100-char overlap balances context richness with retrieval precision.
- **FAISS local index**: Lightweight, no external database needed, persisted to disk for reload.
- **In-memory chat history**: Simple list-based history (last 6 messages) — appropriate for a workshop demo.
- **Threaded servers**: FastAPI runs in a daemon thread while Gradio occupies the main thread for signal handling.
- **Ollama + Mistral**: Fully local LLM inference — no API keys needed, runs offline after setup.
- **Grounding guardrails**: Prompt-level constraints prevent hallucination by forcing context-only answers.

## Known Limitations

- Retrieval limited to top-4 chunks; may miss context spread across many sections.
- Chunk size (500 chars) may split mid-sentence for dense legal text.
- Local LLM (Mistral via Ollama) is slower than cloud APIs when running on CPU.
- Conversation history limited to last 6 messages.
- Single-document only; no cross-document search.
- English-only document support.
