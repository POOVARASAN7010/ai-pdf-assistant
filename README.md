# 🎓 AI PDF Study Assistant Agent

An intelligent, college-ready **Agentic AI web application** built with **Python**, **Streamlit**, **PyPDF**, and the **Google Gemini API (Free Tier via `google-genai`)**. Upload PDF textbooks, lecture notes, or handouts to automatically generate summaries, chapter-wise study notes, interactive multiple-choice quizzes, and strictly grounded Q&A.

---

## ✨ Features

- **PDF Upload & Validation:** Upload any text-based PDF, view filename, page count, word count, and preview extracted text. Handles invalid, encrypted, empty, and scanned/image-only PDFs gracefully.
- **AI PDF Summarizer:** Generates a clear overview, important topics, key points, and quick revision takeaways.
- **AI Notes Generator:** Creates chapter-wise notes in three styles (*Comprehensive*, *Exam Quick Revision*, or *Beginner Friendly*) with simple explanations and highlighted key definitions.
- **AI Quiz Generator:** Builds interactive 4-option multiple-choice quizzes (3–10 questions, Easy/Medium/Hard) with instant grading, correct answers, and explanations.
- **AI Question Answering:** Answers questions strictly from the uploaded PDF content. If an answer is not present in the PDF, the assistant clearly states that it could not find the information.
- **Downloadable Study Materials:** Download generated notes (`.md` and `.txt`), summaries (`.md`), and quizzes with answer keys (`.md`).
- **Agentic AI Workflow:** Uses modular Python task functions, maintains document context, supports Smart Agent Auto-Routing in the chat tab, and records a live workflow activity log in the sidebar.

---

## 📂 Project Folder Structure

```text
ai_pdf_study_assistant/
├── app.py              # Modern Streamlit frontend (blue & purple theme)
├── agent.py            # Agentic AI workflow & Google Gemini API integration (google-genai)
├── pdf_reader.py       # PDF validation and text extraction using PyPDF
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template (never commit .env!)
└── README.md           # Setup, configuration, and usage guide
```

---

## 🤖 Agentic AI Workflow

```text
1. Receive uploaded PDF
        ↓
2. Extract & understand text content (pdf_reader.py)
        ↓
3. Identify the student's study requirement (intent)
        ↓
4. Select dedicated task function (agent.py):
   • generate_summary()
   • generate_notes()
   • generate_quiz()
   • answer_question()
        ↓
5. Generate structured output & display in Streamlit UI
        ↓
6. Download generated notes / summary / quiz
```

---

## ⚙️ Prerequisites

- **Python 3.10+** installed and added to `PATH`
- A free **Google Gemini API key** from https://aistudio.google.com/apikey

---

## 🚀 Setup & Installation (Windows PowerShell)

1. **Open PowerShell and navigate to the project folder:**
   ```powershell
   cd ai_pdf_study_assistant
   ```

2. **Create and activate a virtual environment (recommended):**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
   > If PowerShell blocks script execution, run:
   > ```powershell
   > Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   > ```

3. **Install the required packages:**
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

---

## 🔑 Configure the Google Gemini API Key (Free Tier)

1. **Get a free API key:**
   - Visit https://aistudio.google.com/apikey
   - Sign in with your Google account and click **Create API key**.

2. **Copy `.env.example` to `.env`:**
   ```powershell
   Copy-Item .env.example .env
   ```

3. **Open `.env` in any text editor (e.g., Notepad or VS Code):**
   ```powershell
   notepad .env
   ```

4. **Replace the placeholder with your real Gemini API key:**
   ```env
   GEMINI_API_KEY=your-actual-gemini-api-key-here
   GEMINI_MODEL=gemini-3.6-flash
   ```
   - Never hardcode your API key in Python files.
   - Never commit or upload your `.env` file to GitHub.
   - Optional free-tier models you can try via `GEMINI_MODEL`: `gemini-3.6-flash`, `gemini-3.1-flash-lite`, `gemini-3.8-flash`, or `gemini-2.5-flash`.
   - Note: Google's free tier has per-minute/per-day rate limits and may review submitted prompts to improve its services; do not upload sensitive/confidential documents on the free tier.

---

## ▶️ Run the Application

From inside the `ai_pdf_study_assistant` directory, start Streamlit:

```powershell
python -m streamlit run app.py
```

Streamlit will open the app automatically in your browser at:
`http://localhost:8501`

---

## 🛠️ Troubleshooting

| Issue | Solution |
| --- | --- |
| `API Key Missing` warning | Ensure `.env` exists inside `ai_pdf_study_assistant/` and contains a valid `GEMINI_API_KEY`. Click **Refresh .env Status** in the sidebar. |
| `Authentication failed` | Double-check that your key has no extra quotes or spaces, or regenerate it at https://aistudio.google.com/apikey. |
| `Free-tier rate limit (HTTP 429)` | Wait 30–60 seconds and try again, or switch `GEMINI_MODEL` in `.env` to `gemini-3.1-flash-lite`. |
| `No readable text was found` | The uploaded PDF is likely a scanned image-only PDF. Use a text-based PDF or run OCR first. |
| `Password-protected PDF` | Unlock/decrypt the PDF before uploading. |
| `Could not connect to the Google Gemini API` | Verify your internet connection and firewall/proxy settings. |
| `Model not found` | Update `GEMINI_MODEL` in `.env` to a free-tier model enabled for your key (e.g., `gemini-3.6-flash` or `gemini-3.1-flash-lite`). |

---

## 🎓 Demo Tips for College Presentation

1. Upload a sample chapter PDF (e.g., a lecture handout or project guidelines PDF).
2. Point out the **live metadata cards** (Filename, Pages, Words, Characters) and the **Agent Workflow Tracker** in the sidebar.
3. Generate a **Summary**, then **Notes**, and show the **Download Notes** button.
4. Generate a **5-question Medium Quiz**, answer a few questions interactively, and submit to show auto-grading and explanations.
5. In **Ask AI**, ask:
   - One question that **is** in the PDF (shows grounded answer with page reference).
   - One question that **is not** in the PDF (shows the assistant refusing to hallucinate).
   - Toggle **Smart Agent Auto-Routing** and type `"summarize this PDF"` to demonstrate live agent task routing.
