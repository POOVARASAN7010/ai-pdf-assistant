"""
agent.py
--------
Agentic AI engine powered by the Google Gemini API (official `google-genai` SDK).

Workflow:
1. Receive the uploaded PDF document.
2. Store and prepare the extracted content.
3. Identify the student's study requirement (intent).
4. Select and execute the appropriate task function (summary, notes, quiz, or Q&A).
5. Return structured output and record the workflow trace.
6. Format generated study notes/quizzes for download.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from pdf_reader import PDFDocument, truncate_for_context

# Always look for .env inside the project folder first, then allow standard lookup
PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=PROJECT_DIR / ".env", override=False)

DEFAULT_MODEL = "gemini-3.6-flash"
PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your-api-key-here",
    "your_api_key_here",
    "aiza-your-key-here",
}


class AgentError(Exception):
    """Base exception for friendly AI agent errors."""


class MissingAPIKeyError(AgentError):
    """Raised when GEMINI_API_KEY is missing or still set to a placeholder."""


@dataclass
class WorkflowStepLog:
    """Tracks each agent action for transparent demo display."""

    timestamp: str
    task: str
    detail: str
    status: str = "completed"


def reload_env() -> None:
    """Reload .env so users who add a key while running can refresh easily."""
    load_dotenv(dotenv_path=PROJECT_DIR / ".env", override=True)


def get_model_name() -> str:
    """Return the configured Gemini model ID."""
    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip()
    return model or DEFAULT_MODEL


def get_api_key_status() -> tuple[bool, str]:
    """
    Check whether GEMINI_API_KEY is configured without exposing the key value.

    Returns:
        (is_configured, user_friendly_message)
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return (
            False,
            "GEMINI_API_KEY is missing. Copy `.env.example` to `.env` and add your free Google Gemini API key.",
        )
    if api_key.lower() in PLACEHOLDER_KEYS:
        return (
            False,
            "GEMINI_API_KEY is still set to a placeholder value. Replace it with your real Google AI Studio API key in `.env`.",
        )
    return True, "Gemini API key detected."


def _get_gemini_client() -> genai.Client:
    """Create and return an authenticated Google Gemini client."""
    is_ready, message = get_api_key_status()
    if not is_ready:
        raise MissingAPIKeyError(message)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    return genai.Client(api_key=api_key)


def _extract_response_text(response: Any) -> str:
    """Extract text safely from a Gemini GenerateContentResponse."""
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    # Fallback: manually join non-thought text parts from the first candidate
    candidates = getattr(response, "candidates", None) or []
    parts_text: list[str] = []
    finish_reason = None
    if candidates:
        first = candidates[0]
        finish_reason = getattr(first, "finish_reason", None)
        content = getattr(first, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            if getattr(part, "thought", False):
                continue
            part_text = getattr(part, "text", None)
            if isinstance(part_text, str) and part_text:
                parts_text.append(part_text)

    combined = "\n".join(parts_text).strip()
    if combined:
        return combined

    if finish_reason:
        raise AgentError(
            f"Gemini did not return text (finish reason: {finish_reason}). "
            "Try rephrasing your request or using a different section of the PDF."
        )
    raise AgentError("Gemini returned an empty response. Please try again.")


def _handle_gemini_api_error(exc: genai_errors.APIError, model: str) -> AgentError:
    """Convert google-genai APIError objects into friendly student-facing messages."""
    code = getattr(exc, "code", None)
    message = str(getattr(exc, "message", "") or exc)
    lower_msg = message.lower()

    if code == 429 or "resource_exhausted" in lower_msg or "quota" in lower_msg or "rate limit" in lower_msg:
        return AgentError(
            "Free-tier rate limit or quota reached for the Gemini API (HTTP 429). "
            "Please wait 30–60 seconds and try again, or switch `GEMINI_MODEL` in `.env` "
            "to a lighter free-tier model such as `gemini-3.1-flash-lite`."
        )
    if (
        code in (401, 403)
        or "api_key_invalid" in lower_msg
        or "api key not valid" in lower_msg
        or "invalid api key" in lower_msg
    ):
        return AgentError(
            "Authentication failed: your `GEMINI_API_KEY` appears to be invalid, revoked, "
            "or lacks permission. Check your `.env` file and regenerate a key at "
            "https://aistudio.google.com/apikey if needed."
        )
    if code == 404 or "not found" in lower_msg:
        return AgentError(
            f"The configured Gemini model (`{model}`) was not found or is not available "
            "on your API key/tier. Update `GEMINI_MODEL` in `.env` (for example "
            "`gemini-3.6-flash` or `gemini-3.1-flash-lite`)."
        )
    if code in (500, 502, 503, 504) or "unavailable" in lower_msg or "overloaded" in lower_msg:
        return AgentError(
            f"The Gemini API is temporarily busy or unavailable (HTTP {code}). "
            "Please wait a moment and try again."
        )
    return AgentError(
        f"Google Gemini API returned an error (HTTP {code}): {message}"
    )


def _call_gemini(
    system_prompt: str,
    contents: str | list[genai_types.Content],
    max_output_tokens: int = 4096,
    response_mime_type: str | None = None,
    client: genai.Client | None = None,
) -> str:
    """Send a request to the Google Gemini API with robust error handling."""
    active_client = client or _get_gemini_client()
    model = get_model_name()

    config_kwargs: dict[str, Any] = {
        "system_instruction": system_prompt,
        "max_output_tokens": max_output_tokens,
    }
    if response_mime_type:
        config_kwargs["response_mime_type"] = response_mime_type

    config = genai_types.GenerateContentConfig(**config_kwargs)

    try:
        response = active_client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
        return _extract_response_text(response)
    except MissingAPIKeyError:
        raise
    except genai_errors.APIError as exc:
        raise _handle_gemini_api_error(exc, model) from exc
    except (ConnectionError, TimeoutError) as exc:
        raise AgentError(
            "Could not connect to the Google Gemini API (network/timeout error). "
            "Please check your internet connection and try again."
        ) from exc
    except OSError as exc:
        raise AgentError(
            f"Network error while contacting the Google Gemini API: {exc}"
        ) from exc
    except AgentError:
        raise
    except Exception as exc:
        raise AgentError(
            f"An unexpected error occurred while calling Google Gemini: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Dedicated Task Functions (Step 4 of the Agentic Workflow)
# ---------------------------------------------------------------------------


def generate_summary(
    document_context: str,
    filename: str,
    client: genai.Client | None = None,
) -> str:
    """Summarize the uploaded PDF into clear, student-friendly sections."""
    context, _ = truncate_for_context(document_context)
    system_prompt = (
        "You are an expert academic tutor and AI Study Assistant. "
        "Your job is to summarize study materials accurately using ONLY the provided PDF content. "
        "Write in clear, simple English suitable for college students."
    )
    user_prompt = (
        f"Analyze the PDF document **{filename}** below and produce a well-structured study summary.\n\n"
        "Include these exact Markdown sections:\n"
        "## Overview\n"
        "A short, easy-to-understand summary of what the document is about (1-2 paragraphs).\n\n"
        "## Important Topics\n"
        "A bulleted list of the main topics or chapters covered, with a brief 1-line explanation for each.\n\n"
        "## Key Points\n"
        "Concise, high-value bullet points covering the most important facts, concepts, or formulas.\n\n"
        "## Quick Revision Takeaways\n"
        "3-5 short takeaways a student can review right before an exam.\n\n"
        "Base everything strictly on the PDF content.\n\n"
        f"<pdf_content>\n{context}\n</pdf_content>"
    )
    return _call_gemini(
        system_prompt=system_prompt,
        contents=user_prompt,
        max_output_tokens=3000,
        client=client,
    )


def generate_notes(
    document_context: str,
    filename: str,
    style: str = "Comprehensive",
    client: genai.Client | None = None,
) -> str:
    """Generate structured, chapter-wise study notes with simple explanations and definitions."""
    context, _ = truncate_for_context(document_context)
    style_instructions = {
        "Comprehensive": "Create thorough, well-organized chapter-wise notes suitable for deep understanding.",
        "Exam Quick Revision": "Create crisp, bullet-focused revision notes emphasizing high-yield facts, definitions, and comparisons.",
        "Beginner Friendly": "Explain every concept in very simple everyday English with short analogies or examples grounded in the text.",
    }
    chosen_style = style_instructions.get(style, style_instructions["Comprehensive"])

    system_prompt = (
        "You are an expert educator creating clear study notes for college students. "
        "Use ONLY the information present in the uploaded PDF. "
        "Do not invent facts that are absent from the document."
    )
    user_prompt = (
        f"Create chapter-wise study notes for **{filename}**.\n"
        f"Style requirement: {chosen_style}\n\n"
        "Formatting guidelines:\n"
        "- Organize notes under clear chapter/topic headings (if the PDF has explicit chapters, follow them; "
        "otherwise group logically by topic).\n"
        "- Explain difficult concepts in simple, easy-to-follow English.\n"
        "- Highlight important definitions using a clear **Key Definition:** format (or Markdown blockquote).\n"
        "- Include a **Key Definitions Glossary** section at the end summarizing the most important terms.\n"
        "- Use bullet points, bold keywords, and Markdown tables where helpful.\n\n"
        f"<pdf_content>\n{context}\n</pdf_content>"
    )
    return _call_gemini(
        system_prompt=system_prompt,
        contents=user_prompt,
        max_output_tokens=4500,
        client=client,
    )


def _parse_quiz_json(raw_text: str) -> list[dict[str, Any]]:
    """Parse and validate MCQ quiz JSON returned by Gemini."""
    cleaned = raw_text.strip()

    # Strip optional ```json ... ``` code fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # Fallback: slice from the first '{' to the last '}'
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise AgentError(
            "Could not parse the generated quiz into a structured format. Please try generating again."
        ) from exc

    raw_questions = data.get("questions") if isinstance(data, dict) else None
    if not isinstance(raw_questions, list) or not raw_questions:
        raise AgentError(
            "The AI response did not contain any valid quiz questions. Please try again."
        )

    validated: list[dict[str, Any]] = []
    valid_labels = ("A", "B", "C", "D")

    for item in raw_questions:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        options = item.get("options", {})
        correct = str(item.get("correct_answer", "")).strip().upper()[:1]
        explanation = str(item.get("explanation", "")).strip()

        if not question or not isinstance(options, dict):
            continue

        normalized_options: dict[str, str] = {}
        for label in valid_labels:
            val = options.get(label)
            if val is not None and str(val).strip():
                normalized_options[label] = str(val).strip()

        if len(normalized_options) != 4 or correct not in valid_labels:
            continue

        validated.append(
            {
                "question": question,
                "options": normalized_options,
                "correct_answer": correct,
                "explanation": explanation or "Based on the uploaded PDF content.",
            }
        )

    if not validated:
        raise AgentError(
            "The quiz questions returned did not match the 4-option format. Please try again."
        )

    return validated


def generate_quiz(
    document_context: str,
    filename: str,
    num_questions: int = 5,
    difficulty: str = "Medium",
    client: genai.Client | None = None,
) -> list[dict[str, Any]]:
    """Generate multiple-choice questions (4 options each) grounded in the PDF."""
    context, _ = truncate_for_context(document_context)
    num_questions = max(3, min(10, int(num_questions)))

    system_prompt = (
        "You are an expert examiner creating fair, clear multiple-choice questions (MCQs) "
        "strictly from the provided PDF content. Always respond with valid JSON only—no extra prose."
    )
    user_prompt = (
        f"Generate exactly {num_questions} multiple-choice questions at **{difficulty}** difficulty "
        f"based ONLY on the PDF document **{filename}**.\n\n"
        "Return ONLY a JSON object with this exact schema:\n"
        "{\n"
        '  "questions": [\n'
        "    {\n"
        '      "question": "Clear question text?",\n'
        '      "options": {\n'
        '        "A": "Option A text",\n'
        '        "B": "Option B text",\n'
        '        "C": "Option C text",\n'
        '        "D": "Option D text"\n'
        "      },\n"
        '      "correct_answer": "A",\n'
        '      "explanation": "Brief explanation referencing the concept in the PDF."\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "- Every question must have 4 distinct options labeled A, B, C, and D.\n"
        "- `correct_answer` must be a single letter: A, B, C, or D.\n"
        "- Avoid trick wording; test genuine comprehension.\n"
        "- Output valid JSON only.\n\n"
        f"<pdf_content>\n{context}\n</pdf_content>"
    )
    raw = _call_gemini(
        system_prompt=system_prompt,
        contents=user_prompt,
        max_output_tokens=3500,
        response_mime_type="application/json",
        client=client,
    )
    return _parse_quiz_json(raw)


def answer_question(
    document_context: str,
    filename: str,
    question: str,
    chat_history: list[dict[str, str]] | None = None,
    client: genai.Client | None = None,
) -> str:
    """Answer a student's question strictly using the uploaded PDF content."""
    clean_question = (question or "").strip()
    if not clean_question:
        raise AgentError("Please enter a question before submitting.")

    context, _ = truncate_for_context(document_context)
    system_prompt = (
        "You are a helpful AI PDF Study Assistant. Answer the student's question using ONLY "
        "the information inside the provided PDF document.\n"
        "CRITICAL RULE: If the answer is NOT available or cannot be determined from the PDF content, "
        "clearly and politely state: "
        '"I could not find this information in the uploaded PDF." '
        "Do NOT guess, hallucinate, or bring in outside facts.\n"
        "When the answer IS in the PDF, explain it clearly in simple English and mention the "
        "relevant page number(s) (e.g., Page 2) whenever available."
    )

    contents: list[genai_types.Content] = [
        genai_types.Content(
            role="user",
            parts=[
                genai_types.Part.from_text(
                    text=(
                        f"Here is the study document **{filename}** that we are studying:\n\n"
                        f"<pdf_content>\n{context}\n</pdf_content>\n\n"
                        "Please answer all of my upcoming questions using only this document."
                    )
                )
            ],
        ),
        genai_types.Content(
            role="model",
            parts=[
                genai_types.Part.from_text(
                    text=(
                        f"I have reviewed **{filename}**. I will answer your questions strictly using its content "
                        "and let you know clearly if something is not covered in the PDF."
                    )
                )
            ],
        ),
    ]

    # Include recent conversation turns for natural follow-up questions
    if chat_history:
        for msg in chat_history[-6:]:
            role = msg.get("role")
            content_text = (msg.get("content") or "").strip()
            if role in ("user", "assistant") and content_text:
                gemini_role = "model" if role == "assistant" else "user"
                contents.append(
                    genai_types.Content(
                        role=gemini_role,
                        parts=[genai_types.Part.from_text(text=content_text)],
                    )
                )

    contents.append(
        genai_types.Content(
            role="user",
            parts=[genai_types.Part.from_text(text=clean_question)],
        )
    )

    return _call_gemini(
        system_prompt=system_prompt,
        contents=contents,
        max_output_tokens=2000,
        client=client,
    )


def classify_study_intent(user_request: str) -> str:
    """
    Identify the user's study requirement from natural language (Step 3 of the workflow).

    Returns one of: 'summary', 'notes', 'quiz', 'qa'.
    """
    text = (user_request or "").lower().strip()
    if not text:
        return "qa"

    if any(kw in text for kw in ("quiz", "mcq", "multiple choice", "test me", "practice questions", "mock test")):
        return "quiz"
    if any(kw in text for kw in ("summarize", "summarise", "summary", "overview", "tldr", "tl;dr", "brief")):
        return "summary"
    if any(kw in text for kw in ("make notes", "generate notes", "study notes", "chapter notes", "chapter-wise notes", "create notes", "write notes")):
        return "notes"
    return "qa"


# ---------------------------------------------------------------------------
# Agent Class (Maintains Document Context & Orchestrates the 6-Step Workflow)
# ---------------------------------------------------------------------------


class StudyAssistantAgent:
    """
    Agentic study assistant that maintains uploaded PDF context, routes user
    requirements to specialized Python task functions, and tracks workflow logs.
    """

    def __init__(self) -> None:
        self.document: PDFDocument | None = None
        self.workflow_history: list[WorkflowStepLog] = []

    def _log(self, task: str, detail: str, status: str = "completed") -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.workflow_history.append(
            WorkflowStepLog(timestamp=timestamp, task=task, detail=detail, status=status)
        )

    def load_document(self, document: PDFDocument) -> None:
        """Steps 1 & 2: Receive and store the extracted PDF document context."""
        self.document = document
        self.workflow_history = []
        self._log("Receive PDF", f"Loaded '{document.filename}' ({document.page_count} pages).")
        self._log(
            "Extract & Understand",
            f"Extracted {document.word_count:,} words across {document.page_count} page(s).",
        )

    def clear_document(self) -> None:
        """Clear document context and workflow history."""
        self.document = None
        self.workflow_history = []

    def has_document(self) -> bool:
        """Return True if a PDF document is currently loaded."""
        return self.document is not None

    def run_task(self, task: str, **kwargs: Any) -> Any:
        """Steps 4 & 5: Execute a specific study task function using stored document context."""
        if not self.document:
            raise AgentError("Please upload a PDF document first before running an AI task.")

        normalized_task = task.strip().lower()
        doc = self.document

        if normalized_task == "summary":
            self._log("Select Task", "Routed to generate_summary()")
            result = generate_summary(doc.full_text, doc.filename)
            self._log("Generate Output", "Summary generated successfully.")
            return result

        if normalized_task == "notes":
            style = kwargs.get("style", "Comprehensive")
            self._log("Select Task", f"Routed to generate_notes(style='{style}')")
            result = generate_notes(doc.full_text, doc.filename, style=style)
            self._log("Generate Output", "Chapter-wise study notes generated successfully.")
            return result

        if normalized_task == "quiz":
            num_questions = int(kwargs.get("num_questions", 5))
            difficulty = kwargs.get("difficulty", "Medium")
            self._log(
                "Select Task",
                f"Routed to generate_quiz(num_questions={num_questions}, difficulty='{difficulty}')",
            )
            result = generate_quiz(
                doc.full_text,
                doc.filename,
                num_questions=num_questions,
                difficulty=difficulty,
            )
            self._log("Generate Output", f"Generated {len(result)} quiz question(s).")
            return result

        if normalized_task == "qa":
            question = str(kwargs.get("question", "")).strip()
            chat_history = kwargs.get("chat_history")
            self._log("Select Task", "Routed to answer_question()")
            result = answer_question(
                doc.full_text,
                doc.filename,
                question=question,
                chat_history=chat_history,
            )
            self._log("Generate Output", "Answered student question using PDF context.")
            return result

        raise AgentError(f"Unknown agent task requested: '{task}'.")

    def handle_request(self, user_request: str, **kwargs: Any) -> tuple[str, Any]:
        """Step 3 -> 4 -> 5: Automatically detect user intent and run the matching task."""
        intent = classify_study_intent(user_request)
        self._log("Identify Requirement", f"Detected intent '{intent.upper()}' from prompt.")

        if intent == "qa":
            output = self.run_task("qa", question=user_request, chat_history=kwargs.get("chat_history"))
        elif intent == "quiz":
            output = self.run_task(
                "quiz",
                num_questions=kwargs.get("num_questions", 5),
                difficulty=kwargs.get("difficulty", "Medium"),
            )
        elif intent == "notes":
            output = self.run_task("notes", style=kwargs.get("style", "Comprehensive"))
        else:
            output = self.run_task("summary")

        return intent, output

    def format_notes_for_download(
        self,
        notes_text: str,
        summary_text: str | None = None,
    ) -> str:
        """Step 6: Prepare a clean downloadable Markdown study notes file."""
        title = self.document.filename if self.document else "Study Document"
        page_info = f"{self.document.page_count} page(s)" if self.document else "N/A"
        generated_on = datetime.now().strftime("%Y-%m-%d %H:%M")

        sections = [
            f"# Study Notes: {title}",
            f"- **Source PDF:** {title}",
            f"- **Pages:** {page_info}",
            f"- **Generated On:** {generated_on}",
            f"- **Generated By:** AI PDF Study Assistant Agent (Google Gemini API)",
            "",
            "---",
            "",
        ]
        if summary_text:
            sections.extend(["# Quick Summary", "", summary_text.strip(), "", "---", ""])
        sections.extend(["# Chapter-Wise Study Notes", "", notes_text.strip(), ""])
        return "\n".join(sections)

    def format_quiz_for_download(self, quiz_questions: list[dict[str, Any]]) -> str:
        """Format generated MCQ quiz with answer key into downloadable Markdown."""
        title = self.document.filename if self.document else "Study Document"
        lines = [
            f"# Practice Quiz: {title}",
            f"- **Generated By:** AI PDF Study Assistant Agent",
            f"- **Total Questions:** {len(quiz_questions)}",
            "",
            "---",
            "",
        ]
        for idx, q in enumerate(quiz_questions, start=1):
            lines.append(f"### Q{idx}. {q['question']}")
            for label in ("A", "B", "C", "D"):
                lines.append(f"- **{label}.** {q['options'][label]}")
            lines.append("")

        lines.extend(["---", "", "## Answer Key & Explanations", ""])
        for idx, q in enumerate(quiz_questions, start=1):
            ans = q["correct_answer"]
            lines.append(f"**Q{idx}: {ans} — {q['options'][ans]}**")
            lines.append(f"- *Explanation:* {q['explanation']}")
            lines.append("")
        return "\n".join(lines)
