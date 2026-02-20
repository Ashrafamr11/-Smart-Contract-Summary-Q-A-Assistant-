"""
evaluation.py
-------------
Simple evaluation script for the RAG pipeline.
Measures retrieval relevance and response latency.

Usage:
    python evaluation.py

Requires:
    - A document already uploaded (FAISS index exists on disk).
    - Ollama running locally with Mistral model pulled.
"""

import time
from rag.retriever import retrieve_chunks
from rag.qa_chain import ask_question, summarize_document


# --- Sample evaluation questions ---
# These are generic contract questions suitable for testing any uploaded contract.
EVAL_QUESTIONS = [
    "What are the main parties involved in this contract?",
    "What are the key obligations described in this document?",
    "What is the effective date or duration of this agreement?",
    "Are there any termination clauses mentioned?",
    "What penalties or liabilities are described?",
]


def evaluate_retrieval(questions: list) -> dict:
    """
    Evaluate retrieval quality by checking if chunks are returned
    for each question and measuring retrieval latency.

    Args:
        questions: List of question strings.

    Returns:
        Dict with retrieval metrics.
    """
    results = []

    for q in questions:
        start = time.time()
        try:
            chunks = retrieve_chunks(q)
            latency = time.time() - start
            results.append({
                "question": q,
                "num_chunks": len(chunks),
                "latency_sec": round(latency, 3),
                "success": len(chunks) > 0
            })
        except Exception as e:
            results.append({
                "question": q,
                "num_chunks": 0,
                "latency_sec": 0,
                "success": False,
                "error": str(e)
            })

    # Compute summary metrics
    successful = [r for r in results if r["success"]]
    avg_latency = sum(r["latency_sec"] for r in successful) / max(len(successful), 1)
    hit_rate = len(successful) / max(len(results), 1)

    return {
        "details": results,
        "hit_rate": round(hit_rate, 2),
        "avg_retrieval_latency_sec": round(avg_latency, 3),
        "total_questions": len(results)
    }


def evaluate_qa(questions: list) -> dict:
    """
    Evaluate end-to-end QA quality by running questions through
    the full RAG pipeline and measuring response latency.

    Args:
        questions: List of question strings.

    Returns:
        Dict with QA metrics.
    """
    results = []

    for q in questions:
        start = time.time()
        try:
            response = ask_question(q)
            latency = time.time() - start
            answer = response["answer"]
            sources = response["sources"]

            # Check if answer includes citations (basic heuristic)
            has_citation = any(
                kw in answer.lower()
                for kw in ["chunk", "[chunk", "source", "citation"]
            )

            # Check if answer is a refusal (no info found)
            is_refusal = "not present in the document" in answer.lower()

            results.append({
                "question": q,
                "answer_length": len(answer),
                "num_sources": len(sources),
                "has_citation": has_citation,
                "is_refusal": is_refusal,
                "latency_sec": round(latency, 3),
                "success": True
            })
        except Exception as e:
            results.append({
                "question": q,
                "success": False,
                "error": str(e)
            })

    # Compute summary metrics
    successful = [r for r in results if r["success"]]
    avg_latency = sum(r.get("latency_sec", 0) for r in successful) / max(len(successful), 1)
    citation_rate = sum(1 for r in successful if r.get("has_citation")) / max(len(successful), 1)

    return {
        "details": results,
        "avg_qa_latency_sec": round(avg_latency, 3),
        "citation_rate": round(citation_rate, 2),
        "total_questions": len(results),
        "successful": len(successful)
    }


def evaluate_summarization() -> dict:
    """
    Evaluate the summarization pipeline.

    Returns:
        Dict with summary metrics.
    """
    start = time.time()
    try:
        summary = summarize_document()
        latency = time.time() - start
        return {
            "success": True,
            "summary_length": len(summary),
            "latency_sec": round(latency, 3)
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def run_evaluation():
    """Run the full evaluation pipeline and print results."""

    print("=" * 60)
    print("RAG Pipeline Evaluation Report")
    print("=" * 60)

    # 1. Retrieval evaluation
    print("\n--- Retrieval Evaluation ---")
    retrieval = evaluate_retrieval(EVAL_QUESTIONS)
    print(f"  Hit Rate:             {retrieval['hit_rate'] * 100:.0f}%")
    print(f"  Avg Retrieval Latency: {retrieval['avg_retrieval_latency_sec']:.3f}s")
    for r in retrieval["details"]:
        status = "✅" if r["success"] else "❌"
        print(f"  {status} [{r['latency_sec']:.3f}s] {r['question'][:50]}...")

    # 2. QA evaluation
    print("\n--- QA (End-to-End) Evaluation ---")
    qa = evaluate_qa(EVAL_QUESTIONS)
    print(f"  Success Rate:     {qa['successful']}/{qa['total_questions']}")
    print(f"  Citation Rate:    {qa['citation_rate'] * 100:.0f}%")
    print(f"  Avg QA Latency:   {qa['avg_qa_latency_sec']:.3f}s")
    for r in qa["details"]:
        if r["success"]:
            cite = "📎" if r.get("has_citation") else "⚠️"
            print(f"  ✅ {cite} [{r['latency_sec']:.3f}s] {r['question'][:45]}...")
        else:
            print(f"  ❌ {r.get('error', 'Unknown')[:60]}")

    # 3. Summarization evaluation
    print("\n--- Summarization Evaluation ---")
    summ = evaluate_summarization()
    if summ["success"]:
        print(f"  ✅ Summary generated ({summ['summary_length']} chars, {summ['latency_sec']:.3f}s)")
    else:
        print(f"  ❌ Failed: {summ.get('error', 'Unknown')}")

    # 4. Overall report
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"  Retrieval Hit Rate:    {retrieval['hit_rate'] * 100:.0f}%")
    print(f"  QA Citation Rate:      {qa['citation_rate'] * 100:.0f}%")
    print(f"  Avg Retrieval Latency: {retrieval['avg_retrieval_latency_sec']:.3f}s")
    print(f"  Avg QA Latency:        {qa['avg_qa_latency_sec']:.3f}s")
    meets_target = qa['avg_qa_latency_sec'] < 5.0
    print(f"  Meets <5s Target:      {'✅ Yes' if meets_target else '❌ No'}")

    # Known limitations
    print("\n--- Known Limitations ---")
    print("  • Retrieval limited to top-4 chunks; may miss context spread across many sections.")
    print("  • Chunk size (500 chars) may split mid-sentence for dense legal text.")
    print("  • Local LLM (Mistral via Ollama) is slower than cloud APIs on CPU.")
    print("  • Conversation history limited to last 6 messages.")
    print("  • Single-document only; no cross-document search.")
    print("  • English-only document support.")
    print("=" * 60)


if __name__ == "__main__":
    run_evaluation()
