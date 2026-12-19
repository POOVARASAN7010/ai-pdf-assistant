"""
pdf_reader.py
-------------
Handles validation and text extraction for uploaded PDF documents using PyPDF.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import re
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError


class PDFProcessingError(Exception):
    """Raised when a PDF file cannot be validated, read, or has no extractable text."""


@dataclass
class PDFDocument:
    """Structured representation of an extracted PDF document."""

    filename: str
    page_count: int
    pages: list[str]
    full_text: str
    word_count: int
    char_count: int
    empty_pages: int


def _clean_text(text: str) -> str:
    """Normalize line breaks and excessive whitespace while preserving paragraphs."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "")
    # Collapse runs of spaces/tabs within each line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    # Collapse 3+ consecutive blank lines into a single blank line
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return cleaned.strip()


def _read_raw_bytes(uploaded_file: BinaryIO | bytes) -> tuple[bytes, str]:
    """Read raw bytes and filename from a Streamlit UploadedFile, file object, or bytes."""
    if uploaded_file is None:
        raise PDFProcessingError("No PDF file was provided. Please upload a valid PDF file.")

    if isinstance(uploaded_file, (bytes, bytearray)):
        raw_bytes = bytes(uploaded_file)
        filename = "document.pdf"
    else:
        raw_name = getattr(uploaded_file, "name", "document.pdf") or "document.pdf"
        filename = Path(raw_name).name or "document.pdf"
        if hasattr(uploaded_file, "getvalue"):
            raw_bytes = uploaded_file.getvalue()
        else:
            current_pos = uploaded_file.tell() if hasattr(uploaded_file, "tell") else None
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)
            raw_bytes = uploaded_file.read()
            if current_pos is not None and hasattr(uploaded_file, "seek"):
                uploaded_file.seek(current_pos)

    if not raw_bytes:
        raise PDFProcessingError(
            f"The file '{filename}' is empty. Please upload a valid PDF document."
        )

    return raw_bytes, filename


def extract_text_from_pdf(uploaded_file: BinaryIO | bytes) -> PDFDocument:
    """
    Validate a PDF file and extract structured text from every page.

    Args:
        uploaded_file: A Streamlit UploadedFile, binary file-like object, or raw PDF bytes.

    Returns:
        PDFDocument containing metadata and extracted text.

    Raises:
        PDFProcessingError: If the file is invalid, encrypted, corrupted, or contains no text.
    """
    raw_bytes, filename = _read_raw_bytes(uploaded_file)

    # Check the PDF magic header (allow leading whitespace/BOM if present)
    header_window = raw_bytes[:1024]
    if b"%PDF-" not in header_window:
        raise PDFProcessingError(
            f"'{filename}' does not appear to be a valid PDF file. "
            "Please upload a file with a valid PDF format."
        )

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except PdfReadError as exc:
        raise PDFProcessingError(
            f"Could not read '{filename}'. The PDF file may be corrupted or unsupported. "
            f"Details: {exc}"
        ) from exc
    except Exception as exc:
        raise PDFProcessingError(
            f"Unexpected error while opening '{filename}': {exc}"
        ) from exc

    # Handle password-protected / encrypted PDFs
    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
            if decrypt_result == 0:
                raise PDFProcessingError(
                    f"'{filename}' is password-protected and cannot be read. "
                    "Please upload an unlocked PDF file."
                )
        except PDFProcessingError:
            raise
        except Exception as exc:
            raise PDFProcessingError(
                f"'{filename}' is encrypted and could not be decrypted. "
                "Please upload an unlocked PDF file."
            ) from exc

    try:
        page_count = len(reader.pages)
    except Exception as exc:
        raise PDFProcessingError(
            f"Unable to read pages from '{filename}': {exc}"
        ) from exc

    if page_count == 0:
        raise PDFProcessingError(
            f"'{filename}' contains 0 pages. Please upload a PDF with at least one page."
        )

    extracted_pages: list[str] = []
    formatted_sections: list[str] = []
    empty_pages = 0

    for page_index, page in enumerate(reader.pages, start=1):
        try:
            raw_page_text = page.extract_text() or ""
        except FileNotDecryptedError as exc:
            raise PDFProcessingError(
                f"'{filename}' is encrypted and cannot be extracted."
            ) from exc
        except Exception:
            raw_page_text = ""

        cleaned_page = _clean_text(raw_page_text)
        extracted_pages.append(cleaned_page)

        if cleaned_page:
            formatted_sections.append(f"--- [Page {page_index}] ---\n{cleaned_page}")
        else:
            empty_pages += 1

    full_text = "\n\n".join(formatted_sections).strip()

    if not full_text:
        raise PDFProcessingError(
            f"No readable text was found in '{filename}'. "
            "It may be a scanned/image-only PDF or contain only graphics. "
            "Please upload a text-based PDF (or run OCR on it first)."
        )

    words = full_text.split()
    return PDFDocument(
        filename=filename,
        page_count=page_count,
        pages=extracted_pages,
        full_text=full_text,
        word_count=len(words),
        char_count=len(full_text),
        empty_pages=empty_pages,
    )


def truncate_for_context(text: str, max_chars: int = 180_000) -> tuple[str, bool]:
    """
    Cap extremely large documents so API requests stay reliable and affordable.

    Returns:
        (text_to_send, was_truncated)
    """
    if len(text) <= max_chars:
        return text, False
    truncated = (
        text[:max_chars].rsplit("\n", 1)[0]
        + "\n\n[Note: Document content was truncated due to length limit.]"
    )
    return truncated, True
