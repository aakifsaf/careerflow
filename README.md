# 🚀 CareerFlow — Autonomous Job Scouting, ATS Resume Tailoring & Notion Tracker

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Framework](https://img.shields.io/badge/Orchestration-CrewAI-red)
![Validation](https://img.shields.io/badge/Contracts-Pydantic_v2-purple)
![UI](https://img.shields.io/badge/Frontend-Streamlit-green)

**CareerFlow** is a modular, production-oriented multi-agent GenAI system that scouts direct ATS job portals (Greenhouse, Lever, Ashby, Workable), ranks postings by title/skill relevance, filters opportunities at **>= 75% match** against a base `resume.pdf`, generates a **grounded, single-column ATS-friendly PDF resume**, and syncs matched jobs + tailored resumes to a **Notion Database** (with local SQLite persistence).

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    U[User / Batch CLI / Streamlit] --> S[Scout Agent<br/>Title-Ranked ATS Search + Sanitized Fetch]
    S -->|JobPosting Pydantic| P[Profiler Agent<br/>Grounded FitAnalysis]
    R[PDF Parser<br/>CandidateProfile] --> P
    P -->|score >= 75%| T[ATS Tailor Agent<br/>TailoredResumeContent]
    T --> G[Grounding Guardrail<br/>Verify Companies & Skills]
    G --> PDF[ATS PDF Renderer<br/>Single-Column fpdf2]
    PDF --> DB[(SQLite<br/>Deduplication + Telemetry)]
    PDF --> N[Notion Job Tracker<br/>Database Page + Resume]
```

### Key GenAI Engineering Pillars
- **Strict Pydantic v2 Contracts:** Every agent task enforces `output_pydantic` (`JobPosting`, `FitAnalysis`, `TailoredResumeContent`) and every CrewAI `BaseTool` enforces `args_schema`.
- **Grounded Resume Tailoring (Anti-Hallucination):** `verify_tailored_resume_grounding()` checks that tailored companies and skills exist in the candidate's base resume before rendering the single-column ATS PDF (`data/resumes/`).
- **Deterministic Gating & Deduplication:** Matches are gated deterministically at `>= 75%`, and SQLite prevents re-processing seen URLs or `(company, role)` pairs across batch runs.
- **Notion Database Integration:** `NotionJobTrackerClient` syncs matched roles, scores, skill gaps, URLs, and tailored resumes into a Notion database (with graceful local SQLite fallback when Notion keys are omitted).
- **Security & Prompt-Injection Guardrails:** ATS pages are allowlist-validated (SSRF protection) and wrapped in `<untrusted_job_content>` delimiters.
- **Offline Evaluation Suite:** `src/careerflow/evaluation/run_evals.py` measures schema validity, decision accuracy, score MAE, and skill grounding.

---

## 🛠️ Setup & Usage

### 1. Install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure Environment
Copy `.env.example` to `.env`:
```ini
GOOGLE_API_KEY=your_gemini_api_key_here
CAREERFLOW_MATCH_THRESHOLD=75

# Optional Notion Job Tracker Integration
NOTION_API_KEY=secret_your_notion_integration_token
NOTION_DATABASE_ID=your_notion_database_id
```

### 3. Run Dashboard or Batch CLI
```bash
# Streamlit Command Center
streamlit run app.py

# Batch CLI (e.g., evaluate 3 unseen jobs)
python main.py --query "Python Django Developer" --batch 3
```

---

## 📊 Evaluation & Testing

```bash
# Lint
ruff check .

# Unit & integration tests (mocked external APIs)
pytest -v

# Offline evaluation suite
python -m careerflow.evaluation.run_evals --mode mock
```

## 📄 License
MIT
