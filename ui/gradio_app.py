"""
ui/gradio_app.py
----------------
Gradio web interface with two tabs:
  - Tab 1 (Upload): File uploader with status message.
  - Tab 2 (Chat): Chat window with Q&A and optional summarization.

Communicates with the FastAPI backend via HTTP requests.
"""

import gradio as gr
import requests

# Backend API base URL
API_BASE = "http://localhost:8000"


def upload_file(file):
    """
    Upload a file to the backend API.

    Args:
        file: The file object from Gradio's file uploader.

    Returns:
        Status message string.
    """
    if file is None:
        return "Please select a file to upload."

    try:
        # Open and send the file to the backend
        with open(file.name, "rb") as f:
            files = {"file": (file.name.split("\\")[-1].split("/")[-1], f)}
            response = requests.post(f"{API_BASE}/upload", files=files, timeout=120)

        if response.status_code == 200:
            data = response.json()
            return f"✅ {data['message']} ({data['num_chunks']} chunks created)"
        else:
            error = response.json().get("detail", "Unknown error")
            return f"❌ Upload failed: {error}"

    except requests.ConnectionError:
        return "❌ Cannot connect to backend. Make sure the server is running."
    except Exception as e:
        return f"❌ Error: {str(e)}"


def ask_question(question, chat_history):
    """
    Send a question to the backend and get an answer with sources.

    Args:
        question: The user's question string.
        chat_history: List of message dicts for Gradio chatbot (messages format).

    Returns:
        Updated chat_history and cleared input box.
    """
    # Ensure chat history format is valid list of dicts with role and content
    chat_history = chat_history or []
    if not isinstance(chat_history, list):
        chat_history = []
    
    validated_history = []
    for msg in chat_history:
        if isinstance(msg, dict) and "role" in msg and "content" in msg:
            validated_history.append(msg)
    chat_history = validated_history

    if not question.strip():
        return chat_history, ""

    try:
        response = requests.post(
            f"{API_BASE}/ask",
            json={"question": question},
            timeout=300
        )

        if response.status_code == 200:
            data = response.json()
            answer = data["answer"]

            # Format source citations
            sources = data.get("sources", [])
            if sources:
                source_text = "\n\n📎 **Sources:** " + ", ".join(
                    [f"Chunk {s.get('chunk_index', '?')}" for s in sources]
                )
                answer += source_text
        else:
            error = response.json().get("detail", "Unknown error")
            answer = f"❌ Error: {error}"

    except requests.ConnectionError:
        answer = "❌ Cannot connect to backend. Make sure the server is running."
    except Exception as e:
        answer = f"❌ Error: {str(e)}"

    # Append to chat history using messages format (Gradio default)
    chat_history = chat_history or []
    chat_history.append({"role": "user", "content": question})
    chat_history.append({"role": "assistant", "content": answer})

    return chat_history, ""


def get_summary():
    """
    Request a contract summary from the backend.

    Returns:
        Summary text string.
    """
    try:
        response = requests.get(f"{API_BASE}/summary", timeout=300)

        if response.status_code == 200:
            data = response.json()
            return f"📋 **Contract Summary:**\n\n{data['summary']}"
        else:
            error = response.json().get("detail", "Unknown error")
            return f"❌ Error: {error}"

    except requests.ConnectionError:
        return "❌ Cannot connect to backend. Make sure the server is running."
    except Exception as e:
        return f"❌ Error: {str(e)}"


def create_ui():
    """
    Build and return the Gradio interface with two tabs.
    """
    with gr.Blocks(title="Smart Contract Q&A Assistant") as demo:

        gr.Markdown("# 📄 Smart Contract Q&A Assistant")
        gr.Markdown("Upload a contract (PDF or DOCX) and ask questions about it.")

        # --- Tab 1: Upload ---
        with gr.Tab("📁 Upload"):
            file_input = gr.File(
                label="Upload Contract (PDF or DOCX)",
                file_types=[".pdf", ".docx"]
            )
            upload_btn = gr.Button("Upload & Process")
            upload_status = gr.Textbox(
                label="Status",
                interactive=False,
                placeholder="Upload a file to get started..."
            )

            upload_btn.click(
                fn=upload_file,
                inputs=[file_input],
                outputs=[upload_status]
            )

        # --- Tab 2: Chat ---
        with gr.Tab("💬 Chat"):
            chatbot = gr.Chatbot(
                label="Contract Q&A",
                height=400
            )
            with gr.Row():
                question_input = gr.Textbox(
                    label="Your Question",
                    placeholder="Ask a question about the contract...",
                    scale=4
                )
                send_btn = gr.Button("Send", scale=1)

            # Summary section
            summary_btn = gr.Button("📋 Generate Summary")
            summary_output = gr.Textbox(
                label="Summary",
                interactive=False,
                lines=6
            )

            # Wire up the chat functionality
            send_btn.click(
                fn=ask_question,
                inputs=[question_input, chatbot],
                outputs=[chatbot, question_input]
            )

            # Also allow Enter key to submit
            question_input.submit(
                fn=ask_question,
                inputs=[question_input, chatbot],
                outputs=[chatbot, question_input]
            )

            # Wire up summarization
            summary_btn.click(
                fn=get_summary,
                inputs=[],
                outputs=[summary_output]
            )

    return demo
