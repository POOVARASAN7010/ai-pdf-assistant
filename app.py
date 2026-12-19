"""
app.py
------
Streamlit web dashboard for the AI PDF Study Assistant Agent.
"""

from __future__ import annotations

import hashlib
import html
from pathlib import Path
import re

import streamlit as st

from agent import (
    AgentError,
    MissingAPIKeyError,
    StudyAssistantAgent,
    get_api_key_status,
    get_model_name,
    reload_env,
)
from pdf_reader import PDFProcessingError, extract_text_from_pdf


# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI PDF Study Assistant Agent",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Custom Blue & Purple Theme Styling
# ---------------------------------------------------------------------------

def apply_custom_theme() -> None:
    st.markdown(
        """
        <style>
        /* Force clean light canvas with dark readable text */
        .stApp {
            background: linear-gradient(160deg, #F4F7FF 0%, #F7F4FF 55%, #EEF2FF 100%);
            color: #1E293B;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1E1B4B 0%, #1E3A8A 55%, #4C1D95 100%);
            color: #F8FAFC;
        }

        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] li,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] strong {
            color: #F8FAFC !important;
        }

        [data-testid="stSidebar"] .stButton > button {
            background: rgba(255, 255, 255, 0.14);
            color: #FFFFFF;
            border: 1px solid rgba(255, 255, 255, 0.30);
            border-radius: 10px;
            font-weight: 600;
        }

        [data-testid="stSidebar"] .stButton > button:hover {
            background: rgba(255, 255, 255, 0.25);
            border-color: #FFFFFF;
            color: #FFFFFF;
        }

        /* Hero Banner */
        .hero-banner {
            background: linear-gradient(135deg, #1D4ED8 0%, #4F46E5 50%, #7C3AED 100%);
            padding: 1.8rem 2.2rem;
            border-radius: 18px;
            color: #FFFFFF;
            box-shadow: 0 10px 28px rgba(79, 70, 229, 0.22);
            margin-bottom: 1.4rem;
        }
        .hero-banner h1 {
            color: #FFFFFF !important;
            margin: 0 0 0.35rem 0;
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: -0.02em;
        }
        .hero-banner p {
            color: #E0E7FF !important;
            margin: 0;
            font-size: 1.02rem;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.32);
            border-radius: 999px;
            padding: 0.22rem 0.78rem;
            font-size: 0.8rem;
            font-weight: 600;
            margin-bottom: 0.65rem;
            color: #FFFFFF;
        }

        /* Document metric cards */
        .metric-card {
            background: #FFFFFF;
            border: 1px solid #E0E7FF;
            border-top: 4px solid #6366F1;
            border-radius: 14px;
            padding: 0.95rem 1.15rem;
            box-shadow: 0 4px 12px rgba(30, 58, 138, 0.06);
            margin-bottom: 0.6rem;
        }
        .metric-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }
        .metric-value {
            font-size: 1.25rem;
            font-weight: 800;
            color: #1E3A8A;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }

        /* Content Cards */
        .content-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.35rem 1.55rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
            margin-top: 0.75rem;
            color: #1E293B;
        }

        /* Bordered Streamlit containers used for Summary / Notes cards */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border: 1px solid #E0E7FF !important;
            border-radius: 14px !important;
            padding: 0.5rem 0.75rem !important;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        }

        /* Quiz Question Card */
        .quiz-card {
            background: #FFFFFF;
            border: 1px solid #DDD6FE;
            border-left: 5px solid #7C3AED;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 0.6rem;
            box-shadow: 0 2px 8px rgba(109, 40, 217, 0.06);
        }
        .quiz-title {
            color: #1E293B;
            font-size: 1.02rem;
            font-weight: 700;
            margin: 0;
        }

        /* Primary buttons */
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #2563EB 0%, #7C3AED 100%);
            border: none;
            color: #FFFFFF;
            border-radius: 10px;
            font-weight: 700;
            padding: 0.55rem 1.25rem;
            box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25);
        }
        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #1D4ED8 0%, #6D28D9 100%);
            color: #FFFFFF;
        }

        /* Download button */
        .stDownloadButton > button {
            background: linear-gradient(135deg, #1D4ED8 0%, #4F46E5 100%);
            border: none;
            color: #FFFFFF;
            border-radius: 10px;
            font-weight: 600;
        }
        .stDownloadButton > button:hover {
            background: linear-gradient(135deg, #1E40AF 0%, #4338CA 100%);
            color: #FFFFFF;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background: #FFFFFF;
            padding: 0.45rem;
            border-radius: 14px;
            border: 1px solid #E0E7FF;
            box-shadow: 0 2px 8px rgba(30, 58, 138, 0.05);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            padding: 0.55rem 1.15rem;
            font-weight: 700;
            color: #334155;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #2563EB 0%, #7C3AED 100%) !important;
            color: #FFFFFF !important;
        }

        /* Sidebar info card */
        .sidebar-card {
            background: rgba(255, 255, 255, 0.11);
            border: 1px solid rgba(255, 255, 255, 0.20);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.85rem;
            font-size: 0.88rem;
            line-height: 1.48;
        }

        .status-ok {
            background: rgba(16, 185, 129, 0.22);
            border: 1px solid rgba(110, 231, 183, 0.55);
            color: #ECFDF5;
            border-radius: 10px;
            padding: 0.55rem 0.8rem;
            font-size: 0.86rem;
            font-weight: 600;
            margin-bottom: 0.65rem;
        }
        .status-warn {
            background: rgba(245, 158, 11, 0.22);
            border: 1px solid rgba(252, 211, 77, 0.60);
            color: #FFFBEB;
            border-radius: 10px;
            padding: 0.55rem 0.8rem;
            font-size: 0.86rem;
            font-weight: 600;
            margin-bottom: 0.65rem;
        }

        /* Step indicator list */
        .wf-step {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.24rem 0;
            font-size: 0.84rem;
            color: #E0E7FF;
        }
        .wf-dot-done {
            color: #6EE7B7;
            font-weight: 800;
        }
        .wf-dot-pending {
            color: #A5B4FC;
        }

        /* Subtle uploader polish */
        [data-testid="stFileUploader"] {
            background: #FFFFFF;
            border: 2px dashed #818CF8;
            border-radius: 14px;
            padding: 0.6rem 1rem 0.9rem 1rem;
        }

        /* Keep main text dark and crisp */
        .stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
            color: #1E293B;
        }
        .hero-banner h1, .hero-banner p {
            color: #FFFFFF !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Session State Helpers
# ---------------------------------------------------------------------------

def init_session_state() -> None:
    if "agent" not in st.session_state:
        st.session_state.agent = StudyAssistantAgent()
    if "file_hash" not in st.session_state:
        st.session_state.file_hash = None
    if "summary" not in st.session_state:
        st.session_state.summary = None
    if "notes" not in st.session_state:
        st.session_state.notes = None
    if "notes_style" not in st.session_state:
        st.session_state.notes_style = "Comprehensive"
    if "quiz" not in st.session_state:
        st.session_state.quiz = None
    if "quiz_submitted" not in st.session_state:
        st.session_state.quiz_submitted = False
    if "quiz_answers" not in st.session_state:
        st.session_state.quiz_answers = {}
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "pdf_error" not in st.session_state:
        st.session_state.pdf_error = None


def reset_generated_content() -> None:
    st.session_state.summary = None
    st.session_state.notes = None
    st.session_state.quiz = None
    st.session_state.quiz_submitted = False
    st.session_state.quiz_answers = {}
    st.session_state.chat_history = []


def safe_stem(filename: str) -> str:
    stem = Path(filename).stem
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "study_document"


def compute_file_hash(uploaded_file) -> str:
    return hashlib.sha256(uploaded_file.getvalue()).hexdigest()


def show_friendly_error(error: Exception) -> None:
    if isinstance(error, MissingAPIKeyError):
        st.error(
            f"**API Key Missing:** {error}\n\n"
            "Quick setup:\n"
            "1. Copy `.env.example` to `.env` inside `ai_pdf_study_assistant/`.\n"
            "2. Add `GEMINI_API_KEY=your_real_key_here` (free key at https://aistudio.google.com/apikey).\n"
            "3. Click **Refresh .env Status** in the sidebar (or restart Streamlit)."
        )
    elif isinstance(error, AgentError):
        st.error(f"**AI Assistant Error:** {error}")
    elif isinstance(error, PDFProcessingError):
        st.error(f"**PDF Error:** {error}")
    else:
        st.error(f"**Unexpected Error:** {error}")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar() -> None:
    agent: StudyAssistantAgent = st.session_state.agent
    is_key_ok, key_msg = get_api_key_status()
    model_name = get_model_name()

    with st.sidebar:
        st.markdown("## 🎓 AI Study Assistant")
        st.caption("Powered by Google Gemini (Free Tier) & Streamlit")
        st.divider()

        # API Key status badge
        st.markdown("### 🔑 API Status")
        if is_key_ok:
            st.markdown(
                f'<div class="status-ok">✅ API Key Configured<br><small>Model: {model_name}</small></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="status-warn">⚠️ {key_msg}</div>',
                unsafe_allow_html=True,
            )

        if st.button("Refresh .env Status", use_container_width=True):
            reload_env()
            st.rerun()

        st.divider()

        # Agentic Workflow Tracker
        st.markdown("### 🤖 Agent Workflow")
        has_doc = agent.has_document()
        has_output = bool(
            st.session_state.summary
            or st.session_state.notes
            or st.session_state.quiz
            or st.session_state.chat_history
        )
        has_notes = bool(st.session_state.notes)
        steps = [
            ("1. Receive uploaded PDF", has_doc),
            ("2. Extract & understand content", has_doc),
            ("3. Identify study requirement", has_output),
            ("4. Select dedicated task", has_output),
            ("5. Generate study output", has_output),
            ("6. Download study notes", has_notes),
        ]
        html_steps = "".join(
            f'<div class="wf-step"><span class="{"wf-dot-done" if done else "wf-dot-pending"}">'
            f'{"✔" if done else "○"}</span> <span>{label}</span></div>'
            for label, done in steps
        )
        st.markdown(f'<div class="sidebar-card">{html_steps}</div>', unsafe_allow_html=True)

        # Quick download button in sidebar if notes exist
        if has_notes and has_doc:
            download_md = agent.format_notes_for_download(
                st.session_state.notes,
                summary_text=st.session_state.summary,
            )
            st.download_button(
                label="⬇️ Download Study Notes (.md)",
                data=download_md,
                file_name=f"{safe_stem(agent.document.filename)}_notes.md",
                mime="text/markdown",
                use_container_width=True,
                key="sidebar_download_notes",
            )

        st.divider()

        # Project Info
        st.markdown("### ℹ️ About Project")
        st.markdown(
            """
            <div class="sidebar-card">
                <strong>AI PDF Study Assistant Agent</strong> helps students convert PDF
                textbooks and lecture notes into summaries, chapter-wise notes, practice
                quizzes, and grounded Q&amp;A.<br><br>
                <strong>Tech Stack:</strong><br>
                • Python &amp; Streamlit<br>
                • Google Gemini API (Free Tier)<br>
                • PyPDF Text Extraction<br>
                • Python-dotenv Security
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Recent agent activity log
        if agent.workflow_history:
            with st.expander("🧾 Agent Activity Log", expanded=False):
                for entry in reversed(agent.workflow_history[-8:]):
                    st.markdown(f"**{entry.timestamp} · {entry.task}**\n\n{entry.detail}")

        if st.button("Reset Workspace", use_container_width=True):
            agent.clear_document()
            st.session_state.file_hash = None
            st.session_state.pdf_error = None
            reset_generated_content()
            st.rerun()


# ---------------------------------------------------------------------------
# Main Dashboard Tabs
# ---------------------------------------------------------------------------

def render_summary_tab(agent: StudyAssistantAgent) -> None:
    st.markdown("### 📋 AI PDF Summarizer")
    st.write(
        "Generate a clean, easy-to-understand summary highlighting important topics, "
        "key points, and quick revision takeaways."
    )

    col_btn, col_dl = st.columns([1.4, 1])
    with col_btn:
        if st.button("✨ Generate Summary", type="primary", use_container_width=True, key="btn_summary"):
            with st.spinner("Reading PDF and generating summary with Gemini..."):
                try:
                    st.session_state.summary = agent.run_task("summary")
                except Exception as exc:
                    show_friendly_error(exc)

    if st.session_state.summary:
        with col_dl:
            st.download_button(
                label="⬇️ Download Summary (.md)",
                data=(
                    f"# Summary: {agent.document.filename}\n\n"
                    f"{st.session_state.summary}"
                ),
                file_name=f"{safe_stem(agent.document.filename)}_summary.md",
                mime="text/markdown",
                use_container_width=True,
                key="dl_summary",
            )
        with st.container(border=True):
            st.markdown(st.session_state.summary)
    else:
        st.info("Click **Generate Summary** above to analyze your uploaded PDF.")


def render_notes_tab(agent: StudyAssistantAgent) -> None:
    st.markdown("### 📝 AI Notes Generator")
    st.write(
        "Create chapter-wise notes with difficult concepts explained in simple English "
        "and key definitions clearly highlighted."
    )

    col_style, col_btn = st.columns([1.5, 1])
    with col_style:
        selected_style = st.selectbox(
            "Notes Style",
            options=["Comprehensive", "Exam Quick Revision", "Beginner Friendly"],
            index=["Comprehensive", "Exam Quick Revision", "Beginner Friendly"].index(
                st.session_state.notes_style
            ),
            help="Choose how detailed and exam-focused your generated notes should be.",
        )
        st.session_state.notes_style = selected_style

    with col_btn:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("🧠 Generate Notes", type="primary", use_container_width=True, key="btn_notes"):
            with st.spinner("Generating chapter-wise study notes with Gemini..."):
                try:
                    st.session_state.notes = agent.run_task("notes", style=selected_style)
                except Exception as exc:
                    show_friendly_error(exc)

    if st.session_state.notes:
        include_summary = st.checkbox(
            "Include generated summary at the top of the downloaded notes",
            value=bool(st.session_state.summary),
            disabled=not bool(st.session_state.summary),
        )
        download_content = agent.format_notes_for_download(
            st.session_state.notes,
            summary_text=st.session_state.summary if include_summary else None,
        )

        dl_col1, dl_col2, _ = st.columns([1.1, 1.1, 1.8])
        with dl_col1:
            st.download_button(
                label="⬇️ Download Notes (.md)",
                data=download_content,
                file_name=f"{safe_stem(agent.document.filename)}_notes.md",
                mime="text/markdown",
                use_container_width=True,
                key="dl_notes_md",
            )
        with dl_col2:
            st.download_button(
                label="⬇️ Download Notes (.txt)",
                data=download_content,
                file_name=f"{safe_stem(agent.document.filename)}_notes.txt",
                mime="text/plain",
                use_container_width=True,
                key="dl_notes_txt",
            )

        with st.container(border=True):
            st.markdown(st.session_state.notes)
    else:
        st.info("Select a notes style and click **Generate Notes** to create chapter-wise study notes.")


def render_quiz_tab(agent: StudyAssistantAgent) -> None:
    st.markdown("### 🧪 AI Quiz Generator")
    st.write(
        "Test your understanding with multiple-choice questions generated directly from your PDF. "
        "Each question includes 4 options, the correct answer, and an explanation."
    )

    col_num, col_diff, col_btn = st.columns([1, 1, 1.2])
    with col_num:
        num_questions = st.slider("Number of Questions", min_value=3, max_value=10, value=5)
    with col_diff:
        difficulty = st.selectbox("Difficulty", options=["Easy", "Medium", "Hard"], index=1)
    with col_btn:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("🎯 Generate Quiz", type="primary", use_container_width=True, key="btn_quiz"):
            with st.spinner("Creating multiple-choice quiz with Gemini..."):
                try:
                    st.session_state.quiz = agent.run_task(
                        "quiz",
                        num_questions=num_questions,
                        difficulty=difficulty,
                    )
                    st.session_state.quiz_submitted = False
                    st.session_state.quiz_answers = {}
                except Exception as exc:
                    show_friendly_error(exc)

    quiz_questions = st.session_state.quiz
    if not quiz_questions:
        st.info("Configure question count and difficulty, then click **Generate Quiz**.")
        return

    st.divider()

    # Interactive MCQ Quiz Form
    with st.form("quiz_attempt_form"):
        for idx, q in enumerate(quiz_questions):
            safe_question = html.escape(q["question"])
            st.markdown(
                f'<div class="quiz-card"><p class="quiz-title">Q{idx + 1}. {safe_question}</p></div>',
                unsafe_allow_html=True,
            )
            option_labels = ["A", "B", "C", "D"]
            previous_choice = st.session_state.quiz_answers.get(idx)
            default_index = option_labels.index(previous_choice) if previous_choice in option_labels else None

            choice = st.radio(
                f"Select an answer for Q{idx + 1}:",
                options=option_labels,
                format_func=lambda opt, opts=q["options"]: f"{opt}. {opts[opt]}",
                index=default_index,
                key=f"quiz_radio_{idx}",
                label_visibility="collapsed",
            )
            if choice is not None:
                st.session_state.quiz_answers[idx] = choice
            st.markdown("")

        submitted = st.form_submit_button("✅ Submit Quiz & Show Answers", type="primary")
        if submitted:
            st.session_state.quiz_submitted = True

    # Score, Answer Key & Explanations
    col_show, col_dl = st.columns([1.2, 1.2])
    with col_show:
        if not st.session_state.quiz_submitted:
            if st.button("👀 Reveal All Answers", use_container_width=True):
                st.session_state.quiz_submitted = True
                st.rerun()
    with col_dl:
        quiz_md = agent.format_quiz_for_download(quiz_questions)
        st.download_button(
            label="⬇️ Download Quiz & Answer Key (.md)",
            data=quiz_md,
            file_name=f"{safe_stem(agent.document.filename)}_quiz.md",
            mime="text/markdown",
            use_container_width=True,
            key="dl_quiz",
        )

    if st.session_state.quiz_submitted:
        score = sum(
            1
            for idx, q in enumerate(quiz_questions)
            if st.session_state.quiz_answers.get(idx) == q["correct_answer"]
        )
        total = len(quiz_questions)
        pct = round((score / total) * 100) if total else 0

        if pct >= 80:
            st.success(f"🏆 Great job! Your score: **{score} / {total} ({pct}%)**")
        elif pct >= 50:
            st.info(f"👍 Good effort! Your score: **{score} / {total} ({pct}%)**")
        else:
            st.warning(f"📚 Keep revising! Your score: **{score} / {total} ({pct}%)**")

        with st.expander("📖 Detailed Answers & Explanations", expanded=True):
            for idx, q in enumerate(quiz_questions):
                correct = q["correct_answer"]
                user_ans = st.session_state.quiz_answers.get(idx)
                if user_ans == correct:
                    st.markdown(f"✅ **Q{idx + 1}: Correct!** Answer: **{correct}. {q['options'][correct]}**")
                elif user_ans:
                    st.markdown(
                        f"❌ **Q{idx + 1}: You chose {user_ans}.** "
                        f"Correct Answer: **{correct}. {q['options'][correct]}**"
                    )
                else:
                    st.markdown(
                        f"ℹ️ **Q{idx + 1}: Not answered.** "
                        f"Correct Answer: **{correct}. {q['options'][correct]}**"
                    )
                st.caption(f"Explanation: {q['explanation']}")
                st.markdown("---")


def render_qa_tab(agent: StudyAssistantAgent) -> None:
    st.markdown("### 💬 Ask AI About Your PDF")
    st.write(
        "Ask questions strictly based on the uploaded PDF. If the answer is not in the document, "
        "the assistant will tell you clearly instead of guessing."
    )

    top_col1, top_col2 = st.columns([2.2, 1])
    with top_col1:
        smart_mode = st.toggle(
            "Enable Smart Agent Auto-Routing (detects summary / notes / quiz / Q&A requests)",
            value=False,
            help=(
                "When enabled, prompts like 'summarize this PDF' or 'create a quiz' are "
                "automatically routed to the matching agent task."
            ),
        )
    with top_col2:
        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat History", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

    # Starter prompt buttons when chat is empty
    if not st.session_state.chat_history:
        st.caption("Try a quick question:")
        q1, q2, q3 = st.columns(3)
        starter_question = None
        if q1.button("What are the main objectives of this PDF?", use_container_width=True):
            starter_question = "What are the main objectives of this PDF?"
        if q2.button("List the important definitions explained.", use_container_width=True):
            starter_question = "List the important definitions explained."
        if q3.button("What is the conclusion of this document?", use_container_width=True):
            starter_question = "What is the conclusion of this document?"
    else:
        starter_question = None

    # Render previous messages
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"], avatar="🧑‍🎓" if msg["role"] == "user" else "🤖"):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Ask a question about your uploaded PDF...") or starter_question

    if user_prompt:
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user", avatar="🧑‍🎓"):
            st.markdown(user_prompt)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Searching the PDF and preparing your answer..."):
                try:
                    history_before_current = st.session_state.chat_history[:-1]
                    if smart_mode:
                        intent, result = agent.handle_request(
                            user_prompt,
                            chat_history=history_before_current,
                            style=st.session_state.notes_style,
                        )
                        if intent == "summary":
                            st.session_state.summary = result
                            reply = f"*[Agent routed to **Summary** task — also saved in the Summary tab]*\n\n{result}"
                        elif intent == "notes":
                            st.session_state.notes = result
                            reply = f"*[Agent routed to **Notes** task — also saved in the Notes tab]*\n\n{result}"
                        elif intent == "quiz":
                            st.session_state.quiz = result
                            st.session_state.quiz_submitted = False
                            st.session_state.quiz_answers = {}
                            reply = (
                                f"*[Agent routed to **Quiz** task — generated **{len(result)} MCQs**! "
                                "Open the **Quiz** tab to take it interactively.]*"
                            )
                        else:
                            reply = result
                    else:
                        reply = agent.run_task(
                            "qa",
                            question=user_prompt,
                            chat_history=history_before_current,
                        )
                    st.markdown(reply)
                    st.session_state.chat_history.append({"role": "assistant", "content": reply})
                except Exception as exc:
                    show_friendly_error(exc)


# ---------------------------------------------------------------------------
# Main App Layout
# ---------------------------------------------------------------------------

def main() -> None:
    apply_custom_theme()
    init_session_state()
    render_sidebar()

    agent: StudyAssistantAgent = st.session_state.agent

    # Header Banner
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">🤖 Agentic AI • Google Gemini API • PyPDF</div>
            <h1>🎓 AI PDF Study Assistant Agent</h1>
            <p>
                Upload textbooks, lecture slides, or notes to automatically generate
                summaries, chapter-wise notes, interactive quizzes, and grounded Q&amp;A.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Inform clearly if API key is missing right up front
    is_key_ok, key_msg = get_api_key_status()
    if not is_key_ok:
        st.warning(
            f"**API Key Setup Required:** {key_msg}\n\n"
            "You can still upload and inspect PDFs right now. To run AI generation, add your "
            "`GEMINI_API_KEY` to `ai_pdf_study_assistant/.env` and click **Refresh .env Status** in the sidebar."
        )

    # PDF Upload Section
    st.markdown("### 📤 Upload Study PDF")
    uploaded_file = st.file_uploader(
        "Choose a text-based PDF textbook, handout, or notes file",
        type=["pdf"],
        help="Upload a PDF document to extract text and activate the AI Study Assistant.",
    )

    if uploaded_file is not None:
        current_hash = compute_file_hash(uploaded_file)
        if current_hash != st.session_state.file_hash:
            with st.spinner("Extracting text from your PDF..."):
                try:
                    document = extract_text_from_pdf(uploaded_file)
                    agent.load_document(document)
                    st.session_state.file_hash = current_hash
                    st.session_state.pdf_error = None
                    reset_generated_content()
                except PDFProcessingError as exc:
                    agent.clear_document()
                    st.session_state.file_hash = current_hash
                    st.session_state.pdf_error = str(exc)
                    reset_generated_content()

    if st.session_state.pdf_error:
        st.error(f"**Could not process PDF:** {st.session_state.pdf_error}")
        return

    if not agent.has_document():
        st.markdown(
            """
            <div class="content-card">
                <h3 style="margin-top:0; color:#1E3A8A;">👋 Welcome! How to Get Started</h3>
                <ol style="line-height: 1.85; color:#334155;">
                    <li><strong>Upload a PDF</strong> textbook, lecture handout, or chapter notes above.</li>
                    <li>Explore the <strong>Summary</strong> tab for an instant high-level overview.</li>
                    <li>Open the <strong>Notes</strong> tab to generate and download chapter-wise notes.</li>
                    <li>Use the <strong>Quiz</strong> tab to practice with auto-graded MCQs.</li>
                    <li>Chat in the <strong>Ask AI</strong> tab to get answers strictly grounded in your PDF.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Display PDF metadata cards
    doc = agent.document
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    safe_filename = html.escape(doc.filename)
    with c1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">📄 Filename</div>'
            f'<div class="metric-value" title="{safe_filename}">{safe_filename}</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">📑 Pages</div>'
            f'<div class="metric-value">{doc.page_count}</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">📝 Words</div>'
            f'<div class="metric-value">{doc.word_count:,}</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">🔤 Characters</div>'
            f'<div class="metric-value">{doc.char_count:,}</div></div>',
            unsafe_allow_html=True,
        )

    if doc.empty_pages > 0:
        st.info(
            f"Note: {doc.empty_pages} of {doc.page_count} page(s) contained no extractable text "
            "(for example, cover images or scanned diagrams)."
        )

    if doc.char_count > 180_000:
        st.info(
            "This is a very large PDF. To keep API responses fast and reliable, "
            "the agent analyzes the first ~180,000 characters of extracted text."
        )

    with st.expander("🔍 Preview Extracted PDF Text", expanded=False):
        preview_limit = 4000
        preview_text = doc.full_text[:preview_limit]
        if len(doc.full_text) > preview_limit:
            preview_text += "\n\n... [Preview truncated. Full text is sent to the AI agent.]"
        st.text_area("Extracted Text", value=preview_text, height=220, disabled=True, label_visibility="collapsed")

    st.markdown("")

    # Feature Tabs
    tab_summary, tab_notes, tab_quiz, tab_qa = st.tabs(
        ["📋 Summary", "📝 Notes", "🧪 Quiz", "💬 Ask AI"]
    )

    with tab_summary:
        render_summary_tab(agent)

    with tab_notes:
        render_notes_tab(agent)

    with tab_quiz:
        render_quiz_tab(agent)

    with tab_qa:
        render_qa_tab(agent)


if __name__ == "__main__":
    main()
