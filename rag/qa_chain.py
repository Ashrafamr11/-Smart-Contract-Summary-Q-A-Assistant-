"""
rag/qa_chain.py
---------------
Builds the question-answering chain and summarization function.
Uses Ollama (Mistral) as the local LLM with retrieved context chunks.
Maintains simple in-memory conversation history.
"""

from langchain_core.prompts import PromptTemplate
from rag.retriever import retrieve_chunks
from rag.singletons import RAGSingletons

# --- LLM Configuration ---
LLM_MODEL = "mistral"
LLM_TEMPERATURE = 0

# --- In-memory conversation history ---
# Stores list of {"role": "user"/"assistant", "content": "..."}
conversation_history: list = []


# --- In-memory conversation history ---
QA_PROMPT_TEMPLATE = """You are a helpful assistant that answers questions about contracts.
Use ONLY the following context chunks to answer the question.
If the answer is not found in the context, respond exactly with:
"The information is not present in the document."

Do NOT use any external knowledge. Answer strictly based on the provided context.
Always cite which chunk(s) you used by referencing their chunk index.

Context Chunks:
{context}

Conversation History:
{history}

Question: {question}

Answer (with source citations):"""

QA_PROMPT = PromptTemplate(
    input_variables=["context", "history", "question"],
    template=QA_PROMPT_TEMPLATE
)

# --- Summarization Prompt Template ---
SUMMARY_PROMPT_TEMPLATE = """You are a helpful assistant. Provide a concise summary of the following contract text.
Focus on key parties, obligations, terms, and important clauses.
Use ONLY the provided text. Do NOT add any external information.

Contract Text (from chunks):
{context}

Summary:"""

SUMMARY_PROMPT = PromptTemplate(
    input_variables=["context"],
    template=SUMMARY_PROMPT_TEMPLATE
)


def _format_context(chunks: list) -> str:
    """
    Format retrieved chunks into a single context string for the prompt.
    Each chunk is labeled with its index for citation purposes.
    """
    context_parts = []
    for chunk in chunks:
        idx = chunk["metadata"].get("chunk_index", "?")
        context_parts.append(f"[Chunk {idx}]: {chunk['content']}")
    return "\n\n".join(context_parts)


def _format_history() -> str:
    """
    Format the conversation history into a readable string.
    Shows the last 6 messages to keep context manageable.
    """
    if not conversation_history:
        return "No previous conversation."

    # Keep only last 6 exchanges to avoid exceeding token limits
    recent = conversation_history[-6:]
    history_parts = []
    for msg in recent:
        role = msg["role"].capitalize()
        history_parts.append(f"{role}: {msg['content']}")
    return "\n".join(history_parts)


def ask_question(question: str) -> dict:
    """
    Answer a user question using the RAG pipeline.

    Steps:
        1. Retrieve relevant chunks from FAISS.
        2. Format context and conversation history.
        3. Send prompt to Ollama (Mistral) LLM.
        4. Store Q&A in conversation history.

    Args:
        question: The user's question about the contract.

    Returns:
        Dict with:
            - "answer": the LLM-generated answer with citations
            - "sources": list of source chunk metadata
    """
    # Step 1: Retrieve relevant chunks
    chunks = retrieve_chunks(question)

    # Step 2: Format the prompt inputs
    context = _format_context(chunks)
    history = _format_history()

    # Step 3: Build and invoke the chain
    llm = RAGSingletons.get_llm()
    prompt_text = QA_PROMPT.format(
        context=context,
        history=history,
        question=question
    )
    answer = llm.invoke(prompt_text)

    # Step 4: Update conversation history
    conversation_history.append({"role": "user", "content": question})
    conversation_history.append({"role": "assistant", "content": answer})

    # Step 5: Prepare source references
    sources = [chunk["metadata"] for chunk in chunks]

    return {
        "answer": answer,
        "sources": sources
    }


def summarize_document() -> str:
    """
    Generate a summary of the entire uploaded contract.

    Retrieves a broad set of chunks using a generic query,
    then asks the LLM to produce a concise summary.

    Returns:
        A string containing the contract summary.
    """
    # Use a broad query to retrieve representative chunks
    chunks = retrieve_chunks("Summarize the main terms and obligations of this contract")

    context = _format_context(chunks)

    llm = RAGSingletons.get_llm()
    prompt_text = SUMMARY_PROMPT.format(context=context)
    answer = llm.invoke(prompt_text)

    return answer


def clear_history() -> None:
    """Clear the in-memory conversation history."""
    conversation_history.clear()
