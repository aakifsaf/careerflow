"""Safe, cached PDF resume extraction and CandidateProfile builder."""

import re
from functools import lru_cache
from pathlib import Path

from pypdf import PdfReader

from careerflow.schemas import CandidateProfile

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
YEARS_RE = re.compile(r"(\d+(?:\.\d+)?)\+?\s+years?\s+(?:of\s+)?experience", re.IGNORECASE)

COMMON_SKILLS = (
    "python", "sql", "pytorch", "tensorflow", "langchain", "langgraph", "crewai",
    "pydantic", "fastapi", "flask", "django", "streamlit", "docker", "kubernetes",
    "aws", "gcp", "azure", "rag", "llm", "gemini", "openai", "huggingface",
    "transformers", "git", "linux", "postgresql", "mongodb", "redis", "chromadb",
    "faiss", "pandas", "scikit-learn", "mlops", "react", "typescript", "javascript",
    "oauth", "jwt", "pytest", "graphql",
)

CONTACT_OR_DATE_RE = re.compile(
    r"(@|linkedin\.com|github\.com|\+\d{1,3}\s?\d{6,}|"
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b\s+\d{4}|"
    r"\b(?:19|20)\d{2}\s*[–-]\s*(?:(?:19|20)\d{2}|present|expected)\b)",
    re.IGNORECASE,
)


def resolve_safe_pdf_path(pdf_path: Path, allowed_root: Path | None = None) -> Path:
    """Resolve pdf_path and enforce that it resides inside allowed_root if specified."""
    resolved = pdf_path.resolve()
    if allowed_root is not None:
        root_resolved = allowed_root.resolve()
        if resolved != root_resolved and root_resolved not in resolved.parents:
            raise PermissionError(f"Access denied outside allowed directory: {pdf_path}")
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"Resume PDF not found: {resolved}")
    if resolved.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {resolved.name}")
    return resolved


def extract_text_from_pdf(pdf_path: Path, allowed_root: Path | None = None) -> str:
    """Extract text safely from a PDF file, handling blank/image pages gracefully."""
    safe_path = resolve_safe_pdf_path(pdf_path, allowed_root=allowed_root)
    reader = PdfReader(str(safe_path))
    pages_text = [(page.extract_text() or "").strip() for page in reader.pages]
    combined = "\n".join(text for text in pages_text if text)
    if not combined.strip():
        raise ValueError("No extractable text found in PDF (it may be a scanned image).")
    return combined


def parse_candidate_profile(raw_text: str) -> CandidateProfile:
    """Build a structured CandidateProfile from extracted resume text."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    name = lines[0][:80] if lines else "Candidate"
    # Avoid treating a section header or email as the candidate's name
    if "@" in name or len(name.split()) > 6:
        name = "Candidate"

    email_match = EMAIL_RE.search(raw_text)
    email = email_match.group(0) if email_match else None

    years_match = YEARS_RE.search(raw_text)
    years_exp = float(years_match.group(1)) if years_match else None

    lower_text = raw_text.lower()
    skills = [
        skill for skill in COMMON_SKILLS
        if re.search(rf"\b{re.escape(skill)}\b", lower_text)
    ]

    highlights = [
        line.lstrip("•-* ").strip()
        for line in lines
        if any(char.isdigit() for char in line)
        and len(line) > 25
        and not CONTACT_OR_DATE_RE.search(line)
    ][:5]

    return CandidateProfile(
        name=name,
        email=email,
        skills=skills,
        years_experience=years_exp,
        highlights=highlights,
        raw_text=raw_text,
    )


@lru_cache(maxsize=8)
def _cached_profile(resolved_path: str, mtime_ns: int) -> CandidateProfile:
    raw_text = extract_text_from_pdf(Path(resolved_path))
    return parse_candidate_profile(raw_text)


def load_candidate_profile(pdf_path: Path, allowed_root: Path | None = None) -> CandidateProfile:
    """Load and cache CandidateProfile keyed by file path and modification timestamp."""
    safe_path = resolve_safe_pdf_path(pdf_path, allowed_root=allowed_root)
    return _cached_profile(str(safe_path), safe_path.stat().st_mtime_ns)
