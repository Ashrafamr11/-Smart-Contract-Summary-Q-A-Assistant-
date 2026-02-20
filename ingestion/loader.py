"""
ingestion/loader.py
-------------------
Handles file ingestion for PDF and DOCX documents.
Extracts raw text and returns cleaned plain text.
"""

import os
import fitz  # PyMuPDF
import pdfplumber
from docx import Document


def load_document(file_path: str) -> str:
    """
    Load a document from the given file path and extract its text content.

    Supports:
        - PDF files (.pdf): uses PyMuPDF with pdfplumber as fallback.
        - DOCX files (.docx): uses python-docx.

    Args:
        file_path: Absolute path to the document file.

    Returns:
        Cleaned plain text extracted from the document.

    Raises:
        ValueError: If the file format is not supported.
        FileNotFoundError: If the file does not exist.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return _extract_pdf(file_path)
    elif ext == ".docx":
        return _extract_docx(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}. Only .pdf and .docx are accepted.")


def _extract_pdf(file_path: str) -> str:
    """
    Extract text from a PDF file.
    Primary method: PyMuPDF (fitz).
    Fallback: pdfplumber (for scanned or complex layouts).
    """
    text = ""

    # Primary extraction with PyMuPDF
    try:
        doc = fitz.open(file_path)
        for page in doc:
            text += page.get_text()
        doc.close()
    except Exception:
        text = ""

    # If PyMuPDF returned empty text, try pdfplumber as fallback
    if not text.strip():
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text
        except Exception as e:
            raise RuntimeError(f"Failed to extract text from PDF: {e}")

    return _clean_text(text)


def _extract_docx(file_path: str) -> str:
    """
    Extract text from a DOCX file using python-docx.
    Reads all paragraphs and joins them with newlines.
    """
    try:
        doc = Document(file_path)
        text = "\n".join([para.text for para in doc.paragraphs])
        return _clean_text(text)
    except Exception as e:
        raise RuntimeError(f"Failed to extract text from DOCX: {e}")


def _clean_text(text: str) -> str:
    """
    Basic text cleaning:
    - Strip leading/trailing whitespace.
    - Collapse multiple blank lines into one.
    """
    lines = text.splitlines()
    cleaned_lines = []
    prev_blank = False

    for line in lines:
        stripped = line.strip()
        if stripped == "":
            if not prev_blank:
                cleaned_lines.append("")
            prev_blank = True
        else:
            cleaned_lines.append(stripped)
            prev_blank = False

    return "\n".join(cleaned_lines).strip()
