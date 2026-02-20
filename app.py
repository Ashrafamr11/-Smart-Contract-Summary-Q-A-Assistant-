"""
app.py
------
Main entry point for the Smart Contract Q&A Assistant.
Launches both the FastAPI backend and the Gradio frontend.

Usage:
    python app.py
"""

import threading
import uvicorn
from api.routes import app as fastapi_app
from ui.gradio_app import create_ui
from rag.singletons import RAGSingletons


def run_fastapi():
    """Start the FastAPI server on port 8000."""
    uvicorn.run(fastapi_app, host="0.0.0.0", port=8000, log_level="info")


def run_gradio():
    """Start the Gradio UI on port 7860."""
    demo = create_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)


if __name__ == "__main__":
    print("=" * 50)
    print("Smart Contract Q&A Assistant")
    print("=" * 50)
    print("Starting FastAPI backend on http://localhost:8000")
    print("Starting Gradio frontend on http://localhost:7860")
    print("=" * 50)
    print("Pre-loading models into memory (this may take a moment)...")
    try:
        RAGSingletons.load_all_models()
        print("Models loaded successfully.")
    except Exception as e:
        print(f"Note: Some models could not be pre-loaded: {e}")
    print("=" * 50)

    # Run FastAPI in a background thread
    api_thread = threading.Thread(target=run_fastapi, daemon=True)
    api_thread.start()

    # Run Gradio in the main thread (it handles signals)
    run_gradio()
